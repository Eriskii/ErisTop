#![allow(non_camel_case_types, dead_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_ulonglong, c_void};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::{Instant, SystemTime};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::config::Config;
use crate::data::{
    BatteryInfo, CpuInfo, DiskInfo, GpuCollection, GpuInfo, GpuSupported, History, MemInfo, NetState, ProcInfo,
    ProcState, detect_container, floating_humanizer, now_ms, proc_state_str, sec_to_dhms, trim_cpu_name,
};
use crate::log_debug;
use crate::platform::{Collector, format_sockaddr_ip};

// ---------------------------------------------------------------------------
// Helpers for fast Linux sysfs / procfs reads
// ---------------------------------------------------------------------------
fn read_trimmed(path: impl AsRef<Path>) -> Option<String> {
    let s = fs::read_to_string(path).ok()?;
    let t = s.trim();
    if t.is_empty() { None } else { Some(t.to_string()) }
}

fn read_i64(path: impl AsRef<Path>) -> Option<i64> {
    read_trimmed(path)?.parse().ok()
}

fn unescape_mount_path(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_string();
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\'
            && i + 3 < bytes.len()
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3].is_ascii_digit()
        {
            if let Ok(oct) = u8::from_str_radix(&s[i + 1..i + 4], 8) {
                out.push(oct);
                i += 4;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn normalize_freq(mhz: f64) -> String {
    if mhz > 999_999.0 {
        let mut s = format!("{:.1}", mhz / 1e6);
        s.truncate(3);
        if s.ends_with('.') {
            s.pop();
        }
        format!("{s} THz")
    } else if mhz > 999.0 {
        let mut s = format!("{:.1}", mhz / 1e3);
        s.truncate(3);
        if s.ends_with('.') {
            s.pop();
        }
        format!("{s} GHz")
    } else {
        format!("{mhz:.0} MHz")
    }
}

// ---------------------------------------------------------------------------
// Dynamic dlopen NVIDIA NVML & AMD ROCm SMI + AMD/Intel DRM sysfs GPUs
// ---------------------------------------------------------------------------
#[repr(C)]
#[derive(Default)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

#[repr(C)]
#[derive(Default)]
struct NvmlMemory {
    total: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

struct NvmlBackend {
    lib: *mut c_void,
    devices: Vec<*mut c_void>,
    shutdown: unsafe extern "C" fn() -> c_int,
    get_util: unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_int,
    get_clock: unsafe extern "C" fn(*mut c_void, c_int, *mut c_uint) -> c_int,
    get_pwr: unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int,
    get_pstate: unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int,
    get_temp: unsafe extern "C" fn(*mut c_void, c_int, *mut c_uint) -> c_int,
    get_mem: unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int,
    get_pcie: unsafe extern "C" fn(*mut c_void, c_int, *mut c_uint) -> c_int,
    get_enc: unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut c_uint) -> c_int,
    get_dec: unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut c_uint) -> c_int,
}

impl Drop for NvmlBackend {
    fn drop(&mut self) {
        unsafe {
            (self.shutdown)();
            libc::dlclose(self.lib);
        }
    }
}

impl NvmlBackend {
    unsafe fn load_sym<T>(lib: *mut c_void, name: &CStr) -> Option<T> {
        let p = unsafe { libc::dlsym(lib, name.as_ptr()) };
        if p.is_null() { None } else { Some(unsafe { std::mem::transmute_copy(&p) }) }
    }

    fn init(gpus: &mut GpuCollection) -> Option<Self> {
        let mut lib = ptr::null_mut();
        for cand in [c"libnvidia-ml.so.1", c"libnvidia-ml.so"] {
            lib = unsafe { libc::dlopen(cand.as_ptr(), libc::RTLD_LAZY) };
            if !lib.is_null() {
                break;
            }
        }
        if lib.is_null() {
            return None;
        }
        unsafe {
            let init_fn: unsafe extern "C" fn() -> c_int =
                Self::load_sym(lib, c"nvmlInit_v2").or_else(|| Self::load_sym(lib, c"nvmlInit"))?;
            let shutdown: unsafe extern "C" fn() -> c_int = Self::load_sym(lib, c"nvmlShutdown")?;
            let get_count: unsafe extern "C" fn(*mut c_uint) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetCount_v2").or_else(|| Self::load_sym(lib, c"nvmlDeviceGetCount"))?;
            let get_handle: unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetHandleByIndex_v2")
                    .or_else(|| Self::load_sym(lib, c"nvmlDeviceGetHandleByIndex"))?;
            let get_name: unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetName")?;
            let get_pwr_lim: unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetPowerManagementLimit")?;
            let get_temp_thr: unsafe extern "C" fn(*mut c_void, c_int, *mut c_uint) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetTemperatureThreshold")?;
            let get_util: unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetUtilizationRates")?;
            let get_clock: unsafe extern "C" fn(*mut c_void, c_int, *mut c_uint) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetClockInfo")?;
            let get_pwr: unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetPowerUsage")?;
            let get_pstate: unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetPowerState")?;
            let get_temp: unsafe extern "C" fn(*mut c_void, c_int, *mut c_uint) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetTemperature")?;
            let get_mem: unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetMemoryInfo")?;
            let get_pcie: unsafe extern "C" fn(*mut c_void, c_int, *mut c_uint) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetPcieThroughput")?;
            let get_enc: unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut c_uint) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetEncoderUtilization")?;
            let get_dec: unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut c_uint) -> c_int =
                Self::load_sym(lib, c"nvmlDeviceGetDecoderUtilization")?;

            if init_fn() != 0 {
                libc::dlclose(lib);
                return None;
            }
            let mut count: c_uint = 0;
            if get_count(&mut count) != 0 || count == 0 {
                shutdown();
                libc::dlclose(lib);
                return None;
            }
            let mut devices = Vec::with_capacity(count as usize);
            for i in 0..count {
                let mut h = ptr::null_mut();
                if get_handle(i, &mut h) != 0 || h.is_null() {
                    continue;
                }
                let mut nbuf = [0u8; 96];
                let name = if get_name(h, nbuf.as_mut_ptr() as *mut c_char, nbuf.len() as c_uint) == 0 {
                    let len = nbuf.iter().position(|&b| b == 0).unwrap_or(0);
                    let mut s = String::from_utf8_lossy(&nbuf[..len]).into_owned();
                    for pat in ["NVIDIA", "Nvidia", "(R)", "(TM)"] {
                        s = s.replace(pat, "");
                    }
                    s.trim().to_string()
                } else {
                    format!("NVIDIA GPU {i}")
                };

                let mut g = GpuInfo { name, ..Default::default() };
                let mut pmax: c_uint = 0;
                if get_pwr_lim(h, &mut pmax) == 0 && pmax > 0 {
                    g.pwr_max_usage = pmax as i64;
                    gpus.pwr_total_max += g.pwr_max_usage;
                }
                let mut tmax: c_uint = 0;
                if get_temp_thr(h, 0, &mut tmax) == 0 && tmax > 0 {
                    g.temp_max = tmax as i64;
                }

                let mut u = NvmlUtilization::default();
                let mut m = NvmlMemory::default();
                let mut v: c_uint = 0;
                let mut ps: c_int = 0;
                let mut period: c_uint = 0;
                g.supported = GpuSupported {
                    gpu_utilization: get_util(h, &mut u) == 0,
                    mem_utilization: get_util(h, &mut u) == 0,
                    gpu_clock: get_clock(h, 0, &mut v) == 0,
                    mem_clock: get_clock(h, 2, &mut v) == 0,
                    pwr_usage: get_pwr(h, &mut v) == 0,
                    pwr_state: get_pstate(h, &mut ps) == 0,
                    temp_info: get_temp(h, 0, &mut v) == 0,
                    mem_total: get_mem(h, &mut m) == 0,
                    mem_used: get_mem(h, &mut m) == 0,
                    pcie_txrx: get_pcie(h, 0, &mut v) == 0,
                    encoder_utilization: get_enc(h, &mut v, &mut period) == 0,
                    decoder_utilization: get_dec(h, &mut v, &mut period) == 0,
                };
                gpus.gpus.push(g);
                devices.push(h);
            }
            if devices.is_empty() {
                shutdown();
                libc::dlclose(lib);
                return None;
            }
            Some(Self {
                lib,
                devices,
                shutdown,
                get_util,
                get_clock,
                get_pwr,
                get_pstate,
                get_temp,
                get_mem,
                get_pcie,
                get_enc,
                get_dec,
            })
        }
    }

    fn collect(&self, slice: &mut [GpuInfo], cfg: &Config, max_width: usize) {
        let hist_cap = (max_width * 2).max(256);
        for (h, g) in self.devices.iter().zip(slice.iter_mut()) {
            unsafe {
                if g.supported.gpu_utilization {
                    let mut u = NvmlUtilization::default();
                    if (self.get_util)(*h, &mut u) == 0 {
                        g.gpu_totals.push((u.gpu as i64).clamp(0, 100), hist_cap);
                        g.mem_utilization_percent.push((u.memory as i64).clamp(0, 100), hist_cap);
                    }
                }
                if g.supported.gpu_clock {
                    let mut v: c_uint = 0;
                    if (self.get_clock)(*h, 0, &mut v) == 0 {
                        g.gpu_clock_speed = v;
                    }
                }
                if g.supported.mem_clock {
                    let mut v: c_uint = 0;
                    if (self.get_clock)(*h, 2, &mut v) == 0 {
                        g.mem_clock_speed = v as i64;
                    }
                }
                if g.supported.pwr_usage {
                    let mut v: c_uint = 0;
                    if (self.get_pwr)(*h, &mut v) == 0 {
                        g.pwr_usage = v as i64;
                        if g.pwr_usage > g.pwr_max_usage {
                            g.pwr_max_usage = g.pwr_usage;
                        }
                        let pct = ((g.pwr_usage as f64 * 100.0) / g.pwr_max_usage.max(1) as f64).round() as i64;
                        g.gpu_pwr_totals.push(pct.clamp(0, 100), hist_cap);
                    }
                }
                if g.supported.pwr_state {
                    let mut ps: c_int = 32;
                    if (self.get_pstate)(*h, &mut ps) == 0 {
                        g.pwr_state = ps as i64;
                    }
                }
                if g.supported.temp_info && cfg.check_temp {
                    let mut t: c_uint = 0;
                    if (self.get_temp)(*h, 0, &mut t) == 0 {
                        g.temp.push(t as i64, 20);
                    }
                }
                if g.supported.mem_total {
                    let mut m = NvmlMemory::default();
                    if (self.get_mem)(*h, &mut m) == 0 {
                        g.mem_total = m.total as i64;
                        g.mem_used = m.used as i64;
                        if g.mem_total > 0 {
                            let pct = ((g.mem_used as f64 * 100.0) / g.mem_total as f64).round() as i64;
                            g.gpu_vram_totals.push(pct.clamp(0, 100), hist_cap);
                        }
                    }
                }
                if g.supported.pcie_txrx && cfg.nvml_measure_pcie_speeds {
                    let mut tx: c_uint = 0;
                    let mut rx: c_uint = 0;
                    if (self.get_pcie)(*h, 0, &mut tx) == 0 && (self.get_pcie)(*h, 1, &mut rx) == 0 {
                        g.pcie_tx = tx as i64;
                        g.pcie_rx = rx as i64;
                    }
                } else {
                    g.pcie_tx = -1;
                    g.pcie_rx = -1;
                }
                if g.supported.encoder_utilization {
                    let mut v: c_uint = 0;
                    let mut p: c_uint = 0;
                    if (self.get_enc)(*h, &mut v, &mut p) == 0 {
                        g.encoder_utilization = v as i64;
                    }
                }
                if g.supported.decoder_utilization {
                    let mut v: c_uint = 0;
                    let mut p: c_uint = 0;
                    if (self.get_dec)(*h, &mut v, &mut p) == 0 {
                        g.decoder_utilization = v as i64;
                    }
                }
            }
        }
    }
}

struct SysfsGpuCard {
    device_dir: PathBuf,
    hwmon_dir: Option<PathBuf>,
    power_path: Option<PathBuf>,
    freq_path: Option<PathBuf>,
    is_intel: bool,
}

impl SysfsGpuCard {
    fn discover(gpus: &mut GpuCollection, want_amd: bool, want_intel: bool) -> Vec<Self> {
        let mut cards = Vec::new();
        let Ok(rd) = fs::read_dir("/sys/class/drm") else { return cards };
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());

        for entry in entries {
            let fname = entry.file_name();
            let Some(name_s) = fname.to_str() else { continue };
            let Some(rest) = name_s.strip_prefix("card") else { continue };
            if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let dev_dir = entry.path().join("device");
            let Some(vendor) = read_trimmed(dev_dir.join("vendor")) else { continue };
            let is_amd = vendor.eq_ignore_ascii_case("0x1002");
            let is_intel = vendor.eq_ignore_ascii_case("0x8086");
            if (is_amd && !want_amd) || (is_intel && !want_intel) || (!is_amd && !is_intel) {
                continue;
            }
            let hwmon_dir = fs::read_dir(dev_dir.join("hwmon"))
                .ok()
                .and_then(|mut r| r.next())
                .and_then(|e| e.ok())
                .map(|e| e.path());
            let power_path = hwmon_dir.as_ref().and_then(|h| {
                let p1 = h.join("power1_average");
                if p1.exists() {
                    Some(p1)
                } else {
                    let p2 = h.join("power1_input");
                    if p2.exists() { Some(p2) } else { None }
                }
            });
            let freq_path = if is_intel {
                let p1 = entry.path().join("gt_act_freq_mhz");
                let p2 = entry.path().join("gt/gt0/rps_act_freq_mhz");
                if p1.exists() {
                    Some(p1)
                } else if p2.exists() {
                    Some(p2)
                } else {
                    None
                }
            } else {
                hwmon_dir.as_ref().map(|h| h.join("freq1_input")).filter(|p| p.exists())
            };

            let has_busy = dev_dir.join("gpu_busy_percent").exists();
            let has_vram = dev_dir.join("mem_info_vram_total").exists();
            let has_temp = hwmon_dir.as_ref().is_some_and(|h| h.join("temp1_input").exists());
            if !has_busy && !has_vram && !has_temp && freq_path.is_none() && power_path.is_none() {
                continue;
            }

            let dev_id = read_trimmed(dev_dir.join("device")).unwrap_or_default();
            let name = if is_amd {
                format!("AMD GPU (1002:{})", dev_id.trim_start_matches("0x"))
            } else {
                format!("Intel GPU (8086:{})", dev_id.trim_start_matches("0x"))
            };
            let mut g = GpuInfo { name, pwr_max_usage: 0, ..Default::default() };
            g.supported = GpuSupported {
                gpu_utilization: has_busy,
                mem_utilization: false,
                gpu_clock: freq_path.is_some(),
                mem_clock: false,
                pwr_usage: power_path.is_some(),
                pwr_state: false,
                temp_info: has_temp,
                mem_total: has_vram,
                mem_used: has_vram,
                pcie_txrx: false,
                encoder_utilization: false,
                decoder_utilization: false,
            };
            gpus.gpus.push(g);
            cards.push(Self { device_dir: dev_dir, hwmon_dir, power_path, freq_path, is_intel });
        }
        cards
    }

    fn collect(&self, g: &mut GpuInfo, cfg: &Config, max_width: usize) {
        let hist_cap = (max_width * 2).max(256);
        if g.supported.gpu_utilization
            && let Some(v) = read_i64(self.device_dir.join("gpu_busy_percent"))
        {
            g.gpu_totals.push(v.clamp(0, 100), hist_cap);
        }
        if g.supported.temp_info
            && cfg.check_temp
            && let Some(ref h) = self.hwmon_dir
            && let Some(t) = read_i64(h.join("temp1_input"))
        {
            g.temp.push(t / 1000, 20);
        }
        if g.supported.pwr_usage
            && let Some(ref pp) = self.power_path
            && let Some(uw) = read_i64(pp)
        {
            g.pwr_usage = uw / 1000;
            if g.pwr_usage > g.pwr_max_usage {
                g.pwr_max_usage = g.pwr_usage;
            }
            if g.pwr_max_usage > 0 {
                let pct = ((g.pwr_usage as f64 * 100.0) / g.pwr_max_usage as f64).round() as i64;
                g.gpu_pwr_totals.push(pct.clamp(0, 100), hist_cap);
            }
        }
        if g.supported.gpu_clock
            && let Some(ref fp) = self.freq_path
            && let Some(v) = read_i64(fp)
        {
            g.gpu_clock_speed = if self.is_intel { v.max(0) as u32 } else { (v / 1_000_000).max(0) as u32 };
        }
        if g.supported.mem_total {
            let tot = read_i64(self.device_dir.join("mem_info_vram_total")).unwrap_or(0);
            let used = read_i64(self.device_dir.join("mem_info_vram_used")).unwrap_or(0);
            g.mem_total = tot;
            g.mem_used = used;
            if tot > 0 {
                let pct = ((used as f64 * 100.0) / tot as f64).round() as i64;
                g.gpu_vram_totals.push(pct.clamp(0, 100), hist_cap);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sensor & Battery structures
// ---------------------------------------------------------------------------
struct SensorEntry {
    path: PathBuf,
    temp: i64,
    crit: i64,
}

struct BatteryPath {
    dir: PathBuf,
    dev_type: String,
    energy_now: Option<PathBuf>,
    energy_full: Option<PathBuf>,
    power_now: Option<PathBuf>,
    current_now: Option<PathBuf>,
    voltage_now: Option<PathBuf>,
    online_path: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// Linux PlatformCollector
// ---------------------------------------------------------------------------
pub struct PlatformCollector {
    core_count: usize,
    page_size: u64,
    clk_tck: u64,
    total_mem: u64,

    // CPU ticks
    cpu_old_totals: u64,
    cpu_old_idles: u64,
    cpu_old_fields: [u64; 10],
    core_old_totals: Vec<u64>,
    core_old_idles: Vec<u64>,
    last_total_cputimes: u64,
    old_proc_cputimes: u64,

    // CPU freq & sensors & RAPL
    core_freq_paths: Vec<PathBuf>,
    freq_failed: u8,
    sensors: FxHashMap<String, SensorEntry>,
    cpu_sensor: String,
    core_sensors: Vec<String>,
    core_mapping: FxHashMap<usize, usize>,
    rapl_path: Option<PathBuf>,
    rapl_max_range: u64,
    rapl_prev_uj: u64,
    rapl_prev_time: Instant,

    // Battery
    batteries: FxHashMap<String, BatteryPath>,
    has_battery: bool,

    // GPU backends
    nvml: Option<NvmlBackend>,
    nvml_count: usize,
    sysfs_gpus: Vec<SysfsGpuCard>,

    // Disks
    fstab_mounts: Vec<String>,
    fstab_mtime: Option<SystemTime>,
    ignore_mounts: FxHashSet<String>,
    last_found_disks: Vec<String>,
    old_uptime: f64,

    // Procs
    uid_cache: FxHashMap<u32, String>,
    passwd_mtime: Option<SystemTime>,
    kernel_pids: FxHashSet<u32>,
    kernel_clear_cnt: u16,
    seen_pids: FxHashSet<u32>,
}

impl PlatformCollector {
    fn read_total_mem() -> u64 {
        if let Ok(content) = fs::read_to_string("/proc/meminfo") {
            for line in content.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                        return kb << 10;
                    }
                }
            }
        }
        0
    }

    fn detect_cpu_name() -> String {
        if let Ok(content) = fs::read_to_string("/proc/cpuinfo") {
            for line in content.lines() {
                if line.starts_with("model name")
                    && let Some((_, val)) = line.split_once(':')
                {
                    return trim_cpu_name(val.trim());
                }
            }
        }
        if let Ok(rd) = fs::read_dir("/sys/devices") {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().into_owned();
                if n.starts_with("arm") {
                    let parts: Vec<&str> = n.split('_').collect();
                    if parts.len() >= 2 {
                        let a = crate::term::capitalize(parts[1]);
                        return if parts.len() > 2 { format!("{a} {}", crate::term::capitalize(parts[2])) } else { a };
                    }
                    return crate::term::capitalize(&n);
                }
            }
        }
        "CPU".into()
    }

    fn discover_sensors() -> (FxHashMap<String, SensorEntry>, String, Vec<String>, bool) {
        let mut sensors: FxHashMap<String, SensorEntry> = FxHashMap::default();
        let mut cpu_sensor = String::new();
        let mut core_sensors = Vec::new();
        let mut search_paths: Vec<PathBuf> = Vec::new();
        let mut seen = FxHashSet::default();
        let mut got_coretemp = false;

        if let Ok(rd) = fs::read_dir("/sys/class/hwmon") {
            for e in rd.flatten() {
                if let Ok(canon) = fs::canonicalize(e.path()) {
                    if canon.to_string_lossy().contains("coretemp") {
                        got_coretemp = true;
                    }
                    let dev = canon.join("device");
                    for cand in [dev, canon] {
                        if seen.insert(cand.clone())
                            && let Ok(sub) = fs::read_dir(&cand)
                            && sub.flatten().any(|f| {
                                let n = f.file_name().to_string_lossy().into_owned();
                                n.starts_with("temp") && n.ends_with("_input")
                            })
                        {
                            search_paths.push(cand);
                        }
                    }
                }
            }
        }

        if !got_coretemp && let Ok(rd) = fs::read_dir("/sys/devices/platform/coretemp.0/hwmon") {
            for e in rd.flatten() {
                if let Ok(canon) = fs::canonicalize(e.path())
                    && seen.insert(canon.clone())
                {
                    search_paths.push(canon);
                }
            }
        }

        for dir in &search_paths {
            let pname = read_trimmed(dir.join("name"))
                .unwrap_or_else(|| dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
            let Ok(rd) = fs::read_dir(dir) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                let fname = e.file_name().to_string_lossy().into_owned();
                if !fname.starts_with("temp") || !fname.ends_with("_input") || p.to_string_lossy().contains("nvme") {
                    continue;
                }
                let prefix = fname.trim_end_matches("input");
                let label = read_trimmed(dir.join(format!("{prefix}label")))
                    .unwrap_or_else(|| prefix.trim_end_matches('_').to_string());
                let sname = format!("{pname}/{label}");
                let temp = read_i64(&p).unwrap_or(0) / 1000;
                let crit = read_i64(dir.join(format!("{prefix}crit"))).unwrap_or(95_000) / 1000;
                sensors.insert(sname.clone(), SensorEntry { path: p, temp, crit: if crit > 0 { crit } else { 95 } });

                if cpu_sensor.is_empty()
                    && (label.starts_with("Package id")
                        || label.starts_with("Tdie")
                        || label.starts_with("SoC Temperature"))
                {
                    cpu_sensor = sname;
                } else if (label.starts_with("Core") || label.starts_with("Tccd")) && !core_sensors.contains(&sname) {
                    core_sensors.push(sname);
                }
            }
        }

        // Thermal zone fallback
        if cpu_sensor.is_empty() && Path::new("/sys/class/thermal").is_dir() {
            for i in 0..64 {
                let zdir = PathBuf::from(format!("/sys/class/thermal/thermal_zone{i}"));
                let tpath = zdir.join("temp");
                if !tpath.exists() {
                    break;
                }
                let label = read_trimmed(zdir.join("type")).unwrap_or_else(|| format!("temp{i}"));
                let sname = format!("thermal{i}/{label}");
                let temp = read_i64(&tpath).unwrap_or(0) / 1000;
                let mut crit = 95i64;
                for ii in 0..16 {
                    let tp = zdir.join(format!("trip_point_{ii}_temp"));
                    if !tp.exists() {
                        break;
                    }
                    if read_trimmed(zdir.join(format!("trip_point_{ii}_type"))).as_deref() == Some("critical") {
                        let c = read_i64(&tp).unwrap_or(95_000) / 1000;
                        if c > 0 {
                            crit = c;
                        }
                    }
                }
                sensors.insert(sname, SensorEntry { path: tpath, temp, crit });
            }
        }

        core_sensors.sort();
        core_sensors.sort_by_key(|s| s.len());
        let cpu_temp_only = core_sensors.is_empty();

        if cpu_sensor.is_empty() {
            cpu_sensor = sensors
                .keys()
                .find(|k| {
                    let l = k.to_ascii_lowercase();
                    l.contains("cpu") || l.contains("k10temp")
                })
                .or_else(|| sensors.keys().next())
                .cloned()
                .unwrap_or_default();
        }
        (sensors, cpu_sensor, core_sensors, cpu_temp_only)
    }

    fn build_core_mapping(core_count: usize, num_sensors: usize, custom: &str) -> FxHashMap<usize, usize> {
        let mut map = FxHashMap::default();
        if num_sensors == 0 {
            return map;
        }
        let mut cpu_to_core = FxHashMap::default();
        let mut max_core = 0usize;
        if let Ok(content) = fs::read_to_string("/proc/cpuinfo") {
            let mut cur_cpu = None;
            for line in content.lines() {
                if line.starts_with("processor")
                    && let Some((_, v)) = line.split_once(':')
                {
                    cur_cpu = v.trim().parse::<usize>().ok();
                } else if line.starts_with("core id")
                    && let (Some(cpu), Some((_, v))) = (cur_cpu, line.split_once(':'))
                    && let Ok(cid) = v.trim().parse::<usize>()
                {
                    cpu_to_core.insert(cpu, cid);
                    max_core = max_core.max(cid);
                }
            }
        }
        if !cpu_to_core.is_empty() {
            for (cpu, cid) in cpu_to_core {
                map.insert(cpu, (cid * num_sensors) / (max_core + 1));
            }
        }
        if map.len() < core_count {
            map.clear();
            for i in 0..core_count {
                map.insert(i, (i * num_sensors) / core_count.max(1));
            }
        }
        for pair in custom.split_whitespace() {
            if let Some((a, b)) = pair.split_once(':')
                && let (Ok(x), Ok(y)) = (a.parse::<usize>(), b.parse::<usize>())
                && map.contains_key(&x)
                && y < num_sensors
            {
                map.insert(x, y);
            }
        }
        map
    }

    fn discover_batteries() -> FxHashMap<String, BatteryPath> {
        let mut out = FxHashMap::default();
        let Ok(rd) = fs::read_dir("/sys/class/power_supply") else { return out };
        for e in rd.flatten() {
            let dir = e.path();
            if !dir.is_dir() {
                continue;
            }
            let Some(dtype) = read_trimmed(dir.join("type")) else { continue };
            if dtype != "Battery" && dtype != "UPS" {
                continue;
            }
            if read_i64(dir.join("present")) != Some(1) {
                continue;
            }
            let energy_now = [dir.join("energy_now"), dir.join("charge_now")].into_iter().find(|p| p.exists());
            let energy_full = [dir.join("energy_full"), dir.join("charge_full")].into_iter().find(|p| p.exists());
            if (energy_now.is_none() || energy_full.is_none()) && !dir.join("capacity").exists() {
                continue;
            }
            let power_now = Some(dir.join("power_now")).filter(|p| p.exists());
            let current_now = Some(dir.join("current_now")).filter(|p| p.exists());
            let voltage_now = Some(dir.join("voltage_now")).filter(|p| p.exists());
            let online_path = [
                PathBuf::from("/sys/class/power_supply/AC0/online"),
                PathBuf::from("/sys/class/power_supply/AC/online"),
            ]
            .into_iter()
            .find(|p| p.exists());
            let name = e.file_name().to_string_lossy().into_owned();
            out.insert(
                name,
                BatteryPath {
                    dir,
                    dev_type: dtype,
                    energy_now,
                    energy_full,
                    power_now,
                    current_now,
                    voltage_now,
                    online_path,
                },
            );
        }
        out
    }

    fn read_battery(&self, cfg: &Config) -> BatteryInfo {
        if !self.has_battery || self.batteries.is_empty() {
            return BatteryInfo::default();
        }
        let bp = if cfg.selected_battery != "Auto" {
            self.batteries.get(&cfg.selected_battery)
        } else {
            self.batteries.values().find(|b| b.dev_type == "Battery").or_else(|| self.batteries.values().next())
        };
        let Some(bp) = bp else { return BatteryInfo::default() };

        let en = bp.energy_now.as_ref().and_then(read_i64);
        let ef = bp.energy_full.as_ref().and_then(read_i64);
        let percent = read_i64(bp.dir.join("capacity"))
            .or_else(|| match (en, ef) {
                (Some(n), Some(f)) if f > 0 => Some(((n as f64 * 100.0) / f as f64).round() as i64),
                _ => None,
            })
            .unwrap_or(-1);
        if percent < 0 {
            return BatteryInfo::default();
        }

        let mut status = read_trimmed(bp.dir.join("status")).unwrap_or_else(|| "unknown".into()).to_ascii_lowercase();
        if status == "unknown"
            && let Some(ref op) = bp.online_path
        {
            status = match read_trimmed(op).as_deref() {
                Some("1") if percent < 100 => "charging".into(),
                Some("1") => "full".into(),
                _ => "discharging".into(),
            };
        }

        let pn = bp.power_now.as_ref().and_then(read_i64);
        let cn = bp.current_now.as_ref().and_then(read_i64);
        let vn = bp.voltage_now.as_ref().and_then(read_i64);

        let watts = if let Some(p) = pn {
            (p.abs() as f32) / 1_000_000.0
        } else if let (Some(c), Some(v)) = (cn, vn) {
            ((c.abs() as f64 / 1e6) * (v as f64 / 1e6)) as f32
        } else {
            -1.0
        };

        let mut seconds = -1i64;
        if status == "discharging" {
            if let (Some(n), Some(p)) = (en, pn)
                && p != 0
            {
                seconds = ((n as f64 / p.abs() as f64) * 3600.0).round() as i64;
            } else if let (Some(n), Some(c)) = (en, cn)
                && c != 0
            {
                seconds = ((n as f64 / c.abs() as f64) * 3600.0).round() as i64;
            } else if let Some(m) = read_i64(bp.dir.join("time_to_empty")) {
                seconds = m * 60;
            }
        } else if status == "charging"
            && let (Some(n), Some(f)) = (en, ef)
            && f > n
        {
            if let Some(p) = pn
                && p != 0
            {
                seconds = (((f - n) as f64 / p.abs() as f64) * 3600.0) as i64;
            } else if let Some(c) = cn
                && c != 0
            {
                seconds = (((f - n) as f64 / c.abs() as f64) * 3600.0) as i64;
            }
        }

        BatteryInfo { present: true, percent: percent.clamp(0, 100) as i32, watts, seconds, status }
    }

    fn read_cpu_hz(&mut self, freq_mode: &str) -> String {
        if self.freq_failed > 4 {
            return String::new();
        }
        let mut vals = Vec::with_capacity(self.core_freq_paths.len());
        for p in &self.core_freq_paths {
            if let Some(khz) = read_i64(p)
                && khz > 0
            {
                vals.push(khz as f64 / 1000.0);
                if freq_mode == "first" {
                    break;
                }
            }
        }
        if vals.is_empty()
            && let Ok(content) = fs::read_to_string("/proc/cpuinfo")
        {
            for line in content.lines() {
                if (line.starts_with("cpu MHz") || line.starts_with("CPU MHz"))
                    && let Some((_, v)) = line.split_once(':')
                    && let Ok(mhz) = v.trim().parse::<f64>()
                    && mhz > 1.0
                {
                    vals.push(mhz);
                    if freq_mode == "first" {
                        break;
                    }
                }
            }
        }
        if vals.is_empty() {
            self.freq_failed += 1;
            return String::new();
        }
        if freq_mode == "range" {
            let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = vals.iter().copied().fold(0.0f64, f64::max);
            return format!("{} - {}", normalize_freq(lo), normalize_freq(hi));
        }
        let hz = match freq_mode {
            "lowest" => vals.iter().copied().fold(f64::INFINITY, f64::min),
            "highest" => vals.iter().copied().fold(0.0f64, f64::max),
            "average" => vals.iter().sum::<f64>() / vals.len() as f64,
            _ => vals[0],
        };
        if hz <= 1.0 || hz >= 999_999_999.0 {
            self.freq_failed += 1;
            return String::new();
        }
        normalize_freq(hz)
    }

    fn read_active_cpus(core_count: usize) -> Vec<i32> {
        if let Some(s) = read_trimmed("/sys/fs/cgroup/cpuset.cpus.effective") {
            let mut out = Vec::new();
            for tok in s.split(',') {
                if let Some((a, b)) = tok.split_once('-') {
                    if let (Ok(s0), Ok(s1)) = (a.parse::<i32>(), b.parse::<i32>()) {
                        out.extend(s0..=s1);
                    }
                } else if let Ok(n) = tok.parse::<i32>() {
                    out.push(n);
                }
            }
            if !out.is_empty() {
                return out;
            }
        }
        (0..core_count as i32).collect()
    }

    fn refresh_passwd(&mut self) {
        let mtime = fs::metadata("/etc/passwd").and_then(|m| m.modified()).ok();
        if mtime.is_some() && mtime == self.passwd_mtime {
            return;
        }
        self.passwd_mtime = mtime;
        if let Ok(content) = fs::read_to_string("/etc/passwd") {
            self.uid_cache.clear();
            for line in content.lines() {
                let mut parts = line.split(':');
                let Some(user) = parts.next() else { continue };
                let _ = parts.next();
                if let Some(uid_s) = parts.next()
                    && let Ok(uid) = uid_s.parse::<u32>()
                {
                    self.uid_cache.entry(uid).or_insert_with(|| user.to_string());
                }
            }
        }
    }

    fn resolve_block_stat_path(dev: &Path, mountpoint: &str, fstype: &str, zfs_hide: bool) -> PathBuf {
        if fstype == "zfs" {
            let dev_s = dev.to_string_lossy();
            if zfs_hide {
                let pool = dev_s.split('/').next().unwrap_or(&dev_s);
                let p = PathBuf::from(format!("/proc/spl/kstat/zfs/{pool}"));
                if p.is_dir() {
                    return p;
                }
            } else {
                let pool = dev_s.split('/').next().unwrap_or(&dev_s);
                if let Ok(rd) = fs::read_dir(format!("/proc/spl/kstat/zfs/{pool}")) {
                    for e in rd.flatten() {
                        if e.file_name().to_string_lossy().starts_with("objset")
                            && let Ok(txt) = fs::read_to_string(e.path())
                            && txt.lines().nth(2).is_some_and(|l| l.contains(dev_s.as_ref()))
                        {
                            return e.path();
                        }
                    }
                }
            }
        }

        let orig = dev.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let mut cur = orig.clone();
        let mut stripped = 0usize;
        while cur.len() >= 2 {
            let candidate = PathBuf::from(format!("/sys/block/{cur}/stat"));
            if candidate.exists() {
                if stripped > 0 {
                    let part = PathBuf::from(format!("/sys/block/{cur}/{orig}/stat"));
                    if part.exists() {
                        return part;
                    }
                }
                return candidate;
            }
            cur.pop();
            stripped += 1;
        }

        if dev == Path::new("/dev/root")
            && let Ok(mi) = fs::read_to_string("/proc/self/mountinfo")
        {
            for line in mi.lines() {
                let cols: Vec<&str> = line.split_whitespace().collect();
                if cols.len() >= 5 && unescape_mount_path(cols[4]) == mountpoint {
                    let p = PathBuf::from(format!("/sys/dev/block/{}/stat", cols[2]));
                    if p.exists() {
                        return p;
                    }
                }
            }
        }
        PathBuf::new()
    }

    fn collect_detailed(
        &self,
        pid: u32,
        procs: &mut ProcState,
        total_mem: u64,
        uptime: f64,
        cfg: &Config,
        max_width: usize,
    ) {
        if pid != procs.detailed.last_pid {
            procs.detailed = Default::default();
            procs.detailed.last_pid = pid;
            procs.detailed.skip_smaps = !cfg.proc_info_smaps;
        }
        let Some(p_info) = procs.procs.iter().find(|p| p.pid == pid).cloned() else {
            return;
        };
        procs.detailed.entry = p_info;
        if !cfg.proc_per_core {
            procs.detailed.entry.cpu_p *= self.core_count as f64;
        }
        let cap = max_width.max(32);
        procs.detailed.cpu_percent.push((procs.detailed.entry.cpu_p.round() as i64).clamp(0, 100), cap);

        let elapsed_s = if procs.detailed.entry.state != 'X' {
            (uptime.round() as u64).saturating_sub(procs.detailed.entry.cpu_s / self.clk_tck.max(1))
        } else {
            procs.detailed.entry.death_time
        };
        let mut el = sec_to_dhms(elapsed_s, false, false);
        if el.len() > 8 {
            el.truncate(el.len() - 3);
        }
        procs.detailed.elapsed = el;

        if procs.detailed.parent.is_empty()
            && let Some(par) = procs.procs.iter().find(|p| p.pid == procs.detailed.entry.ppid)
        {
            procs.detailed.parent = par.name.clone();
        }
        procs.detailed.status = proc_state_str(procs.detailed.entry.state).to_string();

        let mut mem_bytes = procs.detailed.entry.mem;
        if !procs.detailed.skip_smaps
            && let Ok(smaps) = fs::read_to_string(format!("/proc/{pid}/smaps"))
        {
            let mut rss_kb = 0u64;
            for line in smaps.lines() {
                if let Some(rest) = line.strip_prefix("Rss:")
                    && let Some(v) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok())
                {
                    rss_kb += v;
                }
            }
            if rss_kb == (procs.detailed.entry.mem >> 10) {
                procs.detailed.skip_smaps = true;
            } else if rss_kb > 0 {
                mem_bytes = rss_kb << 10;
            }
        }
        procs.detailed.mem_bytes.push(mem_bytes as i64, cap);
        procs.detailed.memory = floating_humanizer(mem_bytes, false, 0, false, false, cfg);
        if procs.detailed.first_mem == -1
            || procs.detailed.first_mem < (mem_bytes as i64) / 2
            || procs.detailed.first_mem > (mem_bytes as i64) * 4
        {
            procs.detailed.first_mem = (mem_bytes.saturating_mul(2)).min(total_mem) as i64;
            procs.detailed_redraw_req = true;
        }

        if let Ok(io_txt) = fs::read_to_string(format!("/proc/{pid}/io")) {
            for line in io_txt.lines() {
                if let Some((k, v)) = line.split_once(':') {
                    let val: u64 = v.trim().parse().unwrap_or(0);
                    if k.ends_with("read_bytes") {
                        procs.detailed.io_read = floating_humanizer(val, false, 0, false, false, cfg);
                    } else if k == "write_bytes" {
                        procs.detailed.io_write = floating_humanizer(val, false, 0, false, false, cfg);
                        break;
                    }
                }
            }
        }
    }
}

impl Collector for PlatformCollector {
    fn init(cfg: &mut Config, cpu: &mut CpuInfo, gpus: &mut GpuCollection, mem: &mut MemInfo) -> Self {
        let core_count = (unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }).max(1) as usize;
        let page_size = (unsafe { libc::sysconf(libc::_SC_PAGE_SIZE) }).max(4096) as u64;
        let clk_tck = (unsafe { libc::sysconf(libc::_SC_CLK_TCK) }).max(100) as u64;
        let total_mem = Self::read_total_mem();

        let mut core_freq_paths = Vec::with_capacity(core_count);
        for i in 0..core_count {
            let p = PathBuf::from(format!("/sys/devices/system/cpu/cpufreq/policy{i}/scaling_cur_freq"));
            if p.exists() {
                core_freq_paths.push(p);
            }
        }

        let (sensors, cpu_sensor, core_sensors, cpu_temp_only) = Self::discover_sensors();
        let core_mapping = Self::build_core_mapping(core_count, core_sensors.len(), &cfg.cpu_core_map);
        let batteries = Self::discover_batteries();
        let has_battery = !batteries.is_empty();
        for name in batteries.keys() {
            if !cfg.available_batteries.contains(name) {
                cfg.available_batteries.push(name.clone());
            }
        }

        let rapl_path = PathBuf::from("/sys/class/powercap/intel-rapl:0/energy_uj");
        let (rapl_opt, rapl_init_uj, rapl_max) = if let Some(uj) = read_i64(&rapl_path) {
            let mr = read_i64("/sys/class/powercap/intel-rapl:0/max_energy_range_uj").unwrap_or(0).max(0) as u64;
            (Some(rapl_path), uj.max(0) as u64, mr)
        } else {
            (None, 0, 0)
        };

        // Initialize GPU backends
        let shown_g = cfg.shown_gpus.clone();
        let nvml = if shown_g.contains("nvidia") { NvmlBackend::init(gpus) } else { None };
        let nvml_count = nvml.as_ref().map(|n| n.devices.len()).unwrap_or(0);
        let sysfs_gpus = SysfsGpuCard::discover(gpus, shown_g.contains("amd"), shown_g.contains("intel"));
        gpus.recompute_offsets();

        cpu.cpu_name = Self::detect_cpu_name();
        cpu.core_count = core_count;
        cpu.core_percent = (0..core_count).map(|_| History::with_capacity(48)).collect();
        cpu.temp = (0..=core_count).map(|_| History::with_capacity(24)).collect();
        cpu.temp_max = 95;
        cpu.got_sensors = !sensors.is_empty();
        cpu.cpu_temp_only = cpu_temp_only;
        cpu.supports_watts = rapl_opt.is_some();
        cpu.available_sensors = vec!["Auto".into()];
        let mut skeys: Vec<String> = sensors.keys().cloned().collect();
        skeys.sort();
        cpu.available_sensors.extend(skeys);
        cpu.available_fields = vec![
            "Auto".into(),
            "total".into(),
            "user".into(),
            "nice".into(),
            "system".into(),
            "idle".into(),
            "iowait".into(),
            "irq".into(),
            "softirq".into(),
            "steal".into(),
        ];
        if !gpus.gpus.is_empty() {
            for f in
                ["gpu-totals", "gpu-vram-totals", "gpu-pwr-totals", "gpu-average", "gpu-vram-total", "gpu-pwr-total"]
            {
                cpu.available_fields.push(f.into());
            }
        }
        cpu.container_engine = detect_container();
        mem.total_mem = total_mem;

        let mut kernel_pids = FxHashSet::default();
        kernel_pids.insert(2);

        let mut collector = Self {
            core_count,
            page_size,
            clk_tck,
            total_mem,
            cpu_old_totals: 0,
            cpu_old_idles: 0,
            cpu_old_fields: [0; 10],
            core_old_totals: vec![0; core_count],
            core_old_idles: vec![0; core_count],
            last_total_cputimes: 0,
            old_proc_cputimes: 0,
            core_freq_paths,
            freq_failed: 0,
            sensors,
            cpu_sensor,
            core_sensors,
            core_mapping,
            rapl_path: rapl_opt,
            rapl_max_range: rapl_max,
            rapl_prev_uj: rapl_init_uj,
            rapl_prev_time: Instant::now(),
            batteries,
            has_battery,
            nvml,
            nvml_count,
            sysfs_gpus,
            fstab_mounts: Vec::new(),
            fstab_mtime: None,
            ignore_mounts: FxHashSet::default(),
            last_found_disks: Vec::new(),
            old_uptime: 0.0,
            uid_cache: FxHashMap::default(),
            passwd_mtime: None,
            kernel_pids,
            kernel_clear_cnt: 0,
            seen_pids: FxHashSet::default(),
        };
        collector.old_uptime = collector.system_uptime();
        collector.collect_cpu(cfg, cpu, 120);
        collector.collect_mem(cfg, mem, 120);
        collector.collect_gpus(cfg, gpus, 120);
        log_debug!("Linux collector ready ({core_count} cores, {} GPUs)", gpus.gpus.len());
        collector
    }

    fn refresh_core_mapping(&mut self, cfg: &Config) {
        self.core_mapping = Self::build_core_mapping(self.core_count, self.core_sensors.len(), &cfg.cpu_core_map);
    }

    fn system_uptime(&self) -> f64 {
        read_trimmed("/proc/uptime").and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok()).unwrap_or(0.0)
    }

    fn collect_cpu(&mut self, cfg: &Config, cpu: &mut CpuInfo, max_width: usize) {
        cpu.uptime_secs = self.system_uptime();
        unsafe { libc::getloadavg(cpu.load_avg.as_mut_ptr(), 3) };
        cpu.active_cpus = Some(Self::read_active_cpus(self.core_count));

        let hist_cap = (max_width * 2).max(64);
        if let Ok(stat) = fs::read_to_string("/proc/stat") {
            let mut seen_cores = vec![false; self.core_count];
            for line in stat.lines() {
                if !line.starts_with("cpu") {
                    break;
                }
                let mut parts = line.split_whitespace();
                let Some(label) = parts.next() else { continue };
                let vals: Vec<u64> = parts.filter_map(|p| p.parse::<u64>().ok()).collect();
                if vals.len() < 4 {
                    continue;
                }
                let sum_all: u64 = vals.iter().sum();
                let guest_sum: u64 = vals.get(8..).map(|s| s.iter().sum()).unwrap_or(0);
                let totals = sum_all.saturating_sub(guest_sum);
                let idles = vals[3].saturating_add(vals.get(4).copied().unwrap_or(0));

                if label == "cpu" {
                    self.last_total_cputimes = totals;
                    let dt = totals.saturating_sub(self.cpu_old_totals).max(1);
                    let di = idles.saturating_sub(self.cpu_old_idles);
                    self.cpu_old_totals = totals;
                    self.cpu_old_idles = idles;

                    let total_pct =
                        (((dt.saturating_sub(di)) as f64 * 100.0) / dt as f64).round().clamp(0.0, 100.0) as i64;
                    cpu.total.push(total_pct, hist_cap);

                    let hist_refs: [&mut History; 10] = [
                        &mut cpu.user,
                        &mut cpu.nice,
                        &mut cpu.system,
                        &mut cpu.idle,
                        &mut cpu.iowait,
                        &mut cpu.irq,
                        &mut cpu.softirq,
                        &mut cpu.steal,
                        &mut cpu.guest,
                        &mut cpu.guest_nice,
                    ];
                    for (idx, h) in hist_refs.into_iter().enumerate() {
                        if let Some(&v) = vals.get(idx) {
                            let d = v.saturating_sub(self.cpu_old_fields[idx]);
                            self.cpu_old_fields[idx] = v;
                            let pct = ((d as f64 * 100.0) / dt as f64).round().clamp(0.0, 100.0) as i64;
                            h.push(pct, hist_cap);
                        }
                    }
                } else if let Some(num_s) = label.strip_prefix("cpu")
                    && let Ok(cidx) = num_s.parse::<usize>()
                    && cidx < self.core_count
                {
                    seen_cores[cidx] = true;
                    let dt = totals.saturating_sub(self.core_old_totals[cidx]).max(1);
                    let di = idles.saturating_sub(self.core_old_idles[cidx]);
                    self.core_old_totals[cidx] = totals;
                    self.core_old_idles[cidx] = idles;
                    let pct = (((dt.saturating_sub(di)) as f64 * 100.0) / dt as f64).round().clamp(0.0, 100.0) as i64;
                    cpu.core_percent[cidx].push(pct, 40);
                }
            }
            for (i, seen) in seen_cores.into_iter().enumerate() {
                if !seen {
                    cpu.core_percent[i].push(0, 40);
                }
            }
        }

        if cfg.show_cpu_freq {
            let hz = self.read_cpu_hz(&cfg.freq_mode);
            if !hz.is_empty() {
                cpu.cpu_hz = hz;
            }
        }

        if cfg.show_cpu_watts
            && let Some(ref rp) = self.rapl_path
        {
            if let Some(cur_uj) = read_i64(rp).map(|v| v.max(0) as u64) {
                let elapsed_us = self.rapl_prev_time.elapsed().as_micros().max(1) as f64;
                let diff = if cur_uj >= self.rapl_prev_uj {
                    cur_uj - self.rapl_prev_uj
                } else if self.rapl_max_range > self.rapl_prev_uj {
                    (self.rapl_max_range - self.rapl_prev_uj) + cur_uj
                } else {
                    0
                };
                self.rapl_prev_uj = cur_uj;
                self.rapl_prev_time = Instant::now();
                cpu.usage_watts = (diff as f64 / elapsed_us) as f32;
            }
        }

        if cfg.check_temp && cpu.got_sensors {
            let chosen = if cfg.cpu_sensor != "Auto" && self.sensors.contains_key(&cfg.cpu_sensor) {
                cfg.cpu_sensor.as_str()
            } else {
                self.cpu_sensor.as_str()
            };
            if let Some(s) = self.sensors.get_mut(chosen) {
                if let Some(t) = read_i64(&s.path) {
                    s.temp = t / 1000;
                }
                cpu.temp[0].push(s.temp, 20);
                cpu.temp_max = s.crit;
            }
            if cfg.show_coretemp && !cpu.cpu_temp_only {
                for cs in &self.core_sensors {
                    if let Some(s) = self.sensors.get_mut(cs)
                        && let Some(t) = read_i64(&s.path)
                    {
                        s.temp = t / 1000;
                    }
                }
                for (&core, &sidx) in &self.core_mapping {
                    if core + 1 < cpu.temp.len()
                        && let Some(cs) = self.core_sensors.get(sidx)
                        && let Some(s) = self.sensors.get(cs)
                    {
                        cpu.temp[core + 1].push(s.temp, 20);
                    }
                }
            }
        }

        if cfg.show_battery && self.has_battery {
            cpu.battery = self.read_battery(cfg);
        }
    }

    fn collect_gpus(&mut self, cfg: &Config, gpus: &mut GpuCollection, max_width: usize) {
        if let Some(ref nv) = self.nvml {
            let end = self.nvml_count.min(gpus.gpus.len());
            nv.collect(&mut gpus.gpus[..end], cfg, max_width);
        }
        for (i, card) in self.sysfs_gpus.iter().enumerate() {
            let idx = self.nvml_count + i;
            if idx < gpus.gpus.len() {
                card.collect(&mut gpus.gpus[idx], cfg, max_width);
            }
        }
        gpus.update_aggregates(max_width);
    }

    fn collect_mem(&mut self, cfg: &Config, mem: &mut MemInfo, max_width: usize) {
        let hist_cap = (max_width * 2).max(64);
        mem.total_mem = self.total_mem;
        mem.disks_changed = false;

        let mut arc_size = 0u64;
        let mut arc_min = 0u64;
        if cfg.zfs_arc_cached
            && let Ok(txt) = fs::read_to_string("/proc/spl/kstat/zfs/arcstats")
        {
            for line in txt.lines() {
                let mut it = line.split_whitespace();
                match it.next() {
                    Some("c_min") => {
                        let _ = it.next();
                        arc_min = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                    }
                    Some("size") => {
                        let _ = it.next();
                        arc_size = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                        break;
                    }
                    _ => {}
                }
            }
        }

        let mut got_avail = false;
        mem.swap_total = 0;
        mem.swap_free = 0;
        if let Ok(mi) = fs::read_to_string("/proc/meminfo") {
            for line in mi.lines() {
                let mut it = line.split_whitespace();
                let Some(k) = it.next() else { continue };
                let v = it.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0) << 10;
                match k {
                    "MemTotal:" => {
                        self.total_mem = v;
                        mem.total_mem = v;
                    }
                    "MemFree:" => mem.free = v,
                    "MemAvailable:" => {
                        mem.available = v;
                        got_avail = true;
                    }
                    "Cached:" => mem.cached = v,
                    "SwapTotal:" => mem.swap_total = v,
                    "SwapFree:" => {
                        mem.swap_free = v;
                        break;
                    }
                    _ => {}
                }
            }
        }
        if !got_avail {
            mem.available = mem.free.saturating_add(mem.cached);
        }
        if cfg.zfs_arc_cached && arc_size > 0 {
            mem.cached = mem.cached.saturating_add(arc_size);
            if arc_size > arc_min {
                mem.available = mem.available.saturating_add(arc_size - arc_min);
            }
        }
        mem.used = mem.total_mem.saturating_sub(if mem.available <= mem.total_mem { mem.available } else { mem.free });
        mem.swap_used = mem.swap_total.saturating_sub(mem.swap_free);

        if cfg.show_swap && mem.swap_total > 0 {
            mem.swap_used_pct.push(
                ((mem.swap_used as f64 * 100.0) / mem.swap_total as f64).round().clamp(0.0, 100.0) as i64,
                hist_cap,
            );
            mem.swap_free_pct.push(
                ((mem.swap_free as f64 * 100.0) / mem.swap_total as f64).round().clamp(0.0, 100.0) as i64,
                hist_cap,
            );
            mem.has_swap = true;
        } else {
            mem.has_swap = false;
        }

        let tm = mem.total_mem.max(1) as f64;
        mem.used_pct.push(((mem.used as f64 * 100.0) / tm).round().clamp(0.0, 100.0) as i64, hist_cap);
        mem.available_pct.push(((mem.available as f64 * 100.0) / tm).round().clamp(0.0, 100.0) as i64, hist_cap);
        mem.cached_pct.push(((mem.cached as f64 * 100.0) / tm).round().clamp(0.0, 100.0) as i64, hist_cap);
        mem.free_pct.push(((mem.free as f64 * 100.0) / tm).round().clamp(0.0, 100.0) as i64, hist_cap);

        if cfg.show_disks {
            let uptime = self.system_uptime();
            let mut filter_exclude = false;
            let mut filter: Vec<&str> = Vec::new();
            for (i, tok) in cfg.disks_filter.split_whitespace().enumerate() {
                if i == 0
                    && let Some(rest) = tok.strip_prefix("exclude=")
                {
                    filter_exclude = true;
                    if !rest.is_empty() {
                        filter.push(rest);
                    }
                } else {
                    filter.push(tok);
                }
            }

            let mut phys_fs = FxHashSet::default();
            if cfg.only_physical && !cfg.use_fstab {
                for s in ["zfs", "wslfs", "drvfs"] {
                    phys_fs.insert(s.to_string());
                }
                if let Ok(txt) = fs::read_to_string("/proc/filesystems") {
                    for line in txt.lines() {
                        let first = line.split_whitespace().next().unwrap_or("");
                        if !matches!(first, "" | "nodev" | "squashfs" | "nullfs") {
                            phys_fs.insert(first.to_string());
                        }
                    }
                }
            }

            if cfg.use_fstab {
                let mt = fs::metadata("/etc/fstab").and_then(|m| m.modified()).ok();
                if mt != self.fstab_mtime {
                    self.fstab_mtime = mt;
                    self.fstab_mounts.clear();
                    if let Ok(txt) = fs::read_to_string("/etc/fstab") {
                        for line in txt.lines() {
                            let l = line.trim();
                            if l.is_empty() || l.starts_with('#') {
                                continue;
                            }
                            if let Some(mp) = l.split_whitespace().nth(1)
                                && mp != "none"
                                && mp != "swap"
                            {
                                self.fstab_mounts.push(mp.to_string());
                            }
                        }
                    }
                }
            }

            let mount_src = if Path::new("/etc/mtab").exists() { "/etc/mtab" } else { "/proc/self/mounts" };
            let mut found = Vec::new();
            if let Ok(txt) = fs::read_to_string(mount_src) {
                for line in txt.lines() {
                    let mut it = line.split_whitespace();
                    let (Some(raw_dev), Some(raw_mp), Some(fstype)) = (it.next(), it.next(), it.next()) else {
                        continue;
                    };
                    let mp = unescape_mount_path(raw_mp);
                    if self.ignore_mounts.contains(&mp) || found.contains(&mp) {
                        continue;
                    }
                    if !filter.is_empty() {
                        let matched = filter.iter().any(|&f| f == mp);
                        if (filter_exclude && matched) || (!filter_exclude && !matched) {
                            continue;
                        }
                    }
                    if fstype == "zfs" && raw_dev.contains('/') && cfg.zfs_hide_datasets {
                        continue;
                    }
                    let accept = (!cfg.use_fstab && !cfg.only_physical)
                        || (cfg.use_fstab && self.fstab_mounts.contains(&mp))
                        || (!cfg.use_fstab && cfg.only_physical && phys_fs.contains(fstype));
                    if !accept {
                        continue;
                    }

                    found.push(mp.clone());
                    if !mem.disks.contains_key(&mp) {
                        let dev_path = fs::canonicalize(raw_dev).unwrap_or_else(|_| PathBuf::from(raw_dev));
                        let name = PathBuf::from(&mp)
                            .file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| if mp == "/" { "root".into() } else { mp.clone() });
                        let stat_path = Self::resolve_block_stat_path(&dev_path, &mp, fstype, cfg.zfs_hide_datasets);
                        mem.disks.insert(
                            mp.clone(),
                            DiskInfo {
                                dev: dev_path,
                                name,
                                fstype: fstype.to_string(),
                                stat_path,
                                ..Default::default()
                            },
                        );
                        mem.disks_changed = true;
                    }

                    if let Ok(c_mp) = CString::new(mp.as_str()) {
                        let mut vfs: libc::statvfs = unsafe { std::mem::zeroed() };
                        if unsafe { libc::statvfs(c_mp.as_ptr(), &mut vfs) } == 0 {
                            let d = mem.disks.get_mut(&mp).unwrap();
                            let fr = vfs.f_frsize as i64;
                            d.total = (vfs.f_blocks as i64) * fr;
                            d.free = ((if cfg.disk_free_priv { vfs.f_bfree } else { vfs.f_bavail }) as i64) * fr;
                            d.used = (d.total - d.free).max(0);
                            if d.total > 0 {
                                d.used_percent =
                                    ((d.used as f64 * 100.0) / d.total as f64).round().clamp(0.0, 100.0) as i32;
                                d.free_percent = 100 - d.used_percent;
                            }
                        } else {
                            self.ignore_mounts.insert(mp.clone());
                            mem.disks.remove(&mp);
                            found.pop();
                        }
                    }
                }
            }

            if cfg.swap_disk && mem.has_swap {
                found.push("swap".into());
            }
            let found_set: FxHashSet<&str> = found.iter().map(|s| s.as_str()).collect();
            mem.disks.retain(|k, _| found_set.contains(k.as_str()));
            if found.len() != self.last_found_disks.len() {
                mem.disks_changed = true;
            }
            self.last_found_disks = found;

            mem.disks_order.clear();
            if mem.disks.contains_key("/") {
                mem.disks_order.push("/".into());
            }
            if cfg.swap_disk && mem.has_swap {
                mem.disks_order.push("swap".into());
                let sw = mem
                    .disks
                    .entry("swap".into())
                    .or_insert_with(|| DiskInfo { name: "swap".into(), ..Default::default() });
                sw.total = mem.swap_total as i64;
                sw.used = mem.swap_used as i64;
                sw.free = mem.swap_free as i64;
                sw.used_percent = mem.swap_used_pct.last() as i32;
                sw.free_percent = mem.swap_free_pct.last() as i32;
            }
            for mp in &self.last_found_disks {
                if mp != "/" && mp != "swap" {
                    mem.disks_order.push(mp.clone());
                }
            }
            mem.apply_disks_order(&cfg.disks_order);

            // Disk IO from /sys/block/.../stat
            let dt = (uptime - self.old_uptime).max(0.001);
            mem.disk_ios = 0;
            for (mp, disk) in &mut mem.disks {
                if mp == "swap" || disk.stat_path.as_os_str().is_empty() {
                    continue;
                }
                if disk.stat_path.is_file()
                    && let Ok(txt) = fs::read_to_string(&disk.stat_path)
                {
                    let cols: Vec<i64> = txt.split_whitespace().filter_map(|s| s.parse().ok()).collect();
                    if cols.len() >= 10 {
                        mem.disk_ios += 1;
                        let s_read = cols[2];
                        let s_write = cols[6];
                        let io_ticks = cols[9];
                        if disk.io_read.is_empty() {
                            disk.io_read.push(0, hist_cap);
                            disk.io_write.push(0, hist_cap);
                            disk.io_activity.push(0, hist_cap);
                        } else {
                            disk.io_read.push(((s_read - disk.old_io[0]).max(0)) * 512, hist_cap);
                            disk.io_write.push(((s_write - disk.old_io[1]).max(0)) * 512, hist_cap);
                            let act = (((io_ticks - disk.old_io[2]) as f64) / dt / 10.0).round() as i64;
                            disk.io_activity.push(act.clamp(0, 100), hist_cap);
                        }
                        disk.old_io = [s_read, s_write, io_ticks];
                    }
                }
            }
            self.old_uptime = uptime;
        }
    }

    fn collect_net(&mut self, cfg: &Config, net: &mut NetState, max_width: usize) {
        let mut ifaddrs: *mut libc::ifaddrs = ptr::null_mut();
        if unsafe { libc::getifaddrs(&mut ifaddrs) } != 0 || ifaddrs.is_null() {
            return;
        }
        let mut order: Vec<String> = Vec::new();
        let mut meta: FxHashMap<String, (bool, String, String)> = FxHashMap::default();
        let mut cur = ifaddrs;
        while !cur.is_null() {
            let ifa = unsafe { &*cur };
            if !ifa.ifa_addr.is_null() && !ifa.ifa_name.is_null() {
                let name = unsafe { CStr::from_ptr(ifa.ifa_name) }.to_string_lossy().into_owned();
                let entry = meta.entry(name.clone()).or_insert_with(|| {
                    order.push(name);
                    ((ifa.ifa_flags & libc::IFF_RUNNING as u32) != 0, String::new(), String::new())
                });
                if let Some((is_v6, ip)) = format_sockaddr_ip(ifa.ifa_addr) {
                    if is_v6 && entry.2.is_empty() {
                        entry.2 = ip;
                    } else if !is_v6 && entry.1.is_empty() {
                        entry.1 = ip;
                    }
                }
            }
            cur = ifa.ifa_next;
        }
        unsafe { libc::freeifaddrs(ifaddrs) };

        let rows: Vec<_> = order
            .into_iter()
            .map(|name| {
                let (conn, mut v4, v6) = meta.remove(&name).unwrap_or_default();
                if v4.is_empty() && v6.is_empty() {
                    v4 = read_trimmed(format!("/sys/class/net/{name}/address")).unwrap_or_default();
                }
                let rx = read_i64(format!("/sys/class/net/{name}/statistics/rx_bytes")).unwrap_or(0).max(0) as u64;
                let tx = read_i64(format!("/sys/class/net/{name}/statistics/tx_bytes")).unwrap_or(0).max(0) as u64;
                (name, conn, v4, v6, rx, tx)
            })
            .collect();
        net.update_counters(&rows, now_ms(), cfg, max_width);
    }

    fn collect_procs(&mut self, cfg: &Config, procs: &mut ProcState, total_mem: u64, max_width: usize) {
        self.refresh_passwd();
        self.kernel_clear_cnt += 1;
        if self.kernel_clear_cnt >= 256 {
            self.kernel_clear_cnt = 0;
            self.kernel_pids.clear();
            self.kernel_pids.insert(2);
        }

        let uptime = self.system_uptime();
        let cputimes = self.last_total_cputimes;
        let dt_cpu = cputimes.saturating_sub(self.old_proc_cputimes).max(1);
        let cmult = if cfg.proc_per_core { self.core_count as u64 } else { 1 };

        let mut pid_idx: FxHashMap<u32, usize> =
            FxHashMap::with_capacity_and_hasher(procs.procs.len() + 32, Default::default());
        for (i, p) in procs.procs.iter().enumerate() {
            pid_idx.insert(p.pid, i);
        }
        self.seen_pids.clear();

        let detailed_pid = cfg.detailed_pid as u32;
        let mut got_detailed = false;

        let Ok(rd) = fs::read_dir("/proc") else { return };
        for entry in rd.flatten() {
            let fname = entry.file_name();
            let Some(pid_str) = fname.to_str() else { continue };
            if !pid_str.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
                continue;
            }
            let Ok(pid) = pid_str.parse::<u32>() else { continue };
            if cfg.proc_filter_kernel && self.kernel_pids.contains(&pid) {
                continue;
            }

            let Ok(stat_txt) = fs::read_to_string(format!("/proc/{pid}/stat")) else { continue };
            let Some(rparen) = stat_txt.rfind(')') else { continue };
            let Some(lparen) = stat_txt.find('(') else { continue };
            let comm = &stat_txt[lparen + 1..rparen];
            let rest: Vec<&str> = stat_txt[rparen + 1..].split_whitespace().collect();
            if rest.len() < 22 {
                continue;
            }
            let state = rest[0].chars().next().unwrap_or('?');
            let ppid: u32 = rest[1].parse().unwrap_or(0);
            if cfg.proc_filter_kernel && ppid == 2 {
                self.kernel_pids.insert(pid);
                continue;
            }
            let utime: u64 = rest[11].parse().unwrap_or(0);
            let stime: u64 = rest[12].parse().unwrap_or(0);
            let nice: i64 = rest[16].parse().unwrap_or(0);
            let threads: usize = rest[17].parse().unwrap_or(1);
            let starttime: u64 = rest[19].parse().unwrap_or(0);
            let rss_pages: u64 = rest[21].parse().unwrap_or(0);
            let mut mem_bytes = rss_pages.saturating_mul(self.page_size);
            if mem_bytes >= total_mem
                && let Ok(statm) = fs::read_to_string(format!("/proc/{pid}/statm"))
                && let Some(r2) = statm.split_whitespace().nth(1).and_then(|s| s.parse::<u64>().ok())
            {
                mem_bytes = r2.saturating_mul(self.page_size);
            }

            self.seen_pids.insert(pid);
            let (idx, no_cache) = match pid_idx.get(&pid).copied() {
                Some(i) => {
                    if procs.dead_procs.contains(&pid) {
                        continue;
                    }
                    (i, false)
                }
                None => {
                    if cfg.pause_proc_list {
                        continue;
                    }
                    let i = procs.procs.len();
                    procs.procs.push(ProcInfo { pid, ..Default::default() });
                    pid_idx.insert(pid, i);
                    (i, true)
                }
            };

            if no_cache {
                let cmd = fs::read(format!("/proc/{pid}/cmdline"))
                    .ok()
                    .map(|bytes| {
                        let mut s = String::with_capacity(bytes.len().min(1000));
                        for part in bytes.split(|&b| b == 0).filter(|p| !p.is_empty()) {
                            if !s.is_empty() {
                                s.push(' ');
                            }
                            s.push_str(&String::from_utf8_lossy(part));
                            if s.len() >= 1000 {
                                s.truncate(1000);
                                break;
                            }
                        }
                        s
                    })
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| comm.to_string());

                let mut user = String::new();
                if let Ok(st) = fs::read_to_string(format!("/proc/{pid}/status")) {
                    for l in st.lines() {
                        if let Some(r) = l.strip_prefix("Uid:")
                            && let Some(uid) = r.split_whitespace().next().and_then(|s| s.parse::<u32>().ok())
                        {
                            user = self.uid_cache.get(&uid).cloned().unwrap_or_else(|| uid.to_string());
                            break;
                        }
                    }
                }
                let p = &mut procs.procs[idx];
                p.name = comm.to_string();
                p.cmd = cmd;
                p.ppid = ppid;
                p.user = user;
                p.cpu_s = starttime;
            }

            let cpu_t = utime.saturating_add(stime);
            let p = &mut procs.procs[idx];
            if p.cpu_t == 0 && no_cache {
                p.cpu_t = cpu_t;
            }
            p.state = state;
            p.p_nice = nice;
            p.threads = threads;
            p.mem = mem_bytes;
            let raw_p = ((cmult * 1000 * cpu_t.saturating_sub(p.cpu_t)) / dt_cpu) as f64 / 10.0;
            p.cpu_p = raw_p.clamp(0.0, 100.0 * self.core_count as f64);
            let age_ticks = ((uptime * self.clk_tck as f64) - (p.cpu_s as f64)).max(1.0);
            p.cpu_c = (cpu_t as f64) / age_ticks;
            p.cpu_t = cpu_t;

            if cfg.show_detailed && pid == detailed_pid {
                got_detailed = true;
            }
        }

        if !cfg.pause_proc_list {
            let seen = &self.seen_pids;
            procs.procs.retain(|p| seen.contains(&p.pid));
            procs.dead_procs.clear();
        } else {
            for p in &mut procs.procs {
                if !self.seen_pids.contains(&p.pid) {
                    if p.state != 'X' {
                        p.death_time = (uptime.round() as u64).saturating_sub(p.cpu_s / self.clk_tck.max(1));
                        p.state = 'X';
                    }
                    procs.dead_procs.insert(p.pid);
                    if !cfg.keep_dead_proc_usage {
                        p.cpu_p = 0.0;
                        p.mem = 0;
                    }
                }
            }
        }

        if cfg.show_detailed && detailed_pid > 0 {
            if got_detailed {
                self.collect_detailed(detailed_pid, procs, total_mem, uptime, cfg, max_width);
            } else if procs.detailed.status != "Dead" {
                procs.detailed.status = "Dead".into();
                procs.detailed_redraw_req = true;
            }
        }

        self.old_proc_cputimes = cputimes;
    }
}
