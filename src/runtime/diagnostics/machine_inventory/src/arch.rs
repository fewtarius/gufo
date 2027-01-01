//! The AMD GPU architectures Gufo supports. `src/runtime/hip/arch.hpp` has the
//! same rules for C++; `tests/runtime/diagnostics/machine_inventory_test.cpp`
//! compares the two.
//!
//! gfx1151 (Strix Halo) is the reference target. The gfx11 family (RDNA3, e.g.
//! the Radeon 780M in a 7840U) and gfx12 also run the production kernels: the
//! wave64-only translation units are compiled with -mwavefrontsize64, which
//! RDNA3 accepts and executes. This list must stay in step with
//! GUFO_SUPPORTED_HIP_ARCHITECTURES in CMakeLists.txt.

pub const GFX1150: &str = "gfx1150";
pub const GFX1151: &str = "gfx1151";

/// The supported targets, in the order of GUFO_SUPPORTED_HIP_ARCHITECTURES.
pub const SUPPORTED: [&str; 11] = [
    "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153",
    "gfx1200", "gfx1201", "gfx1250",
];

pub fn is_rdna35(arch: &[u8]) -> bool {
    target(arch).is_some()
}

/// The target `arch` names, without its feature flags: a supported target
/// whose bytes `arch` starts with. Its `gcnArchName` carries the feature
/// suffixes ("gfx1150:sramecc+:xnack-").
pub(crate) fn target(arch: &[u8]) -> Option<&'static str> {
    SUPPORTED.into_iter().find(|target| arch.starts_with(target.as_bytes()))
}

/// The target of a PCI id, for when HIP does not report the card.
///
/// A PCI id cannot always identify an architecture: AMD reuses ids across
/// silicon. The HIP query is authoritative; this table only provides a
/// fallback for the case where the HIP runtime is unavailable. The comparison
/// ignores case: the kernel writes the device id in uppercase hex in a
/// device's uevent (PCI_ID=1002:15BF) while the table is lowercase.
pub fn pci_target(pci_id: &[u8]) -> Option<&'static str> {
    const ENTRIES: [(&[u8], &str); 23] = [
        (b"1002:1586", GFX1151),
        (b"1002:1587", GFX1151),
        (b"1002:1588", GFX1151),
        (b"1002:150e", GFX1150),
        // Phoenix (gfx1103)
        (b"1002:15bf", "gfx1103"),
        (b"1002:15be", "gfx1103"),
        (b"1002:15c0", "gfx1103"),
        (b"1002:15e0", "gfx1103"),
        (b"1002:15e1", "gfx1103"),
        (b"1002:15c8", "gfx1103"),
        (b"1002:15c9", "gfx1103"),
        (b"1002:15ca", "gfx1103"),
        (b"1002:15cb", "gfx1103"),
        // Navi 31 / 32 / 33 (gfx1100 / gfx1101 / gfx1102)
        (b"1002:1636", "gfx1100"),
        (b"1002:1637", "gfx1100"),
        (b"1002:1638", "gfx1100"),
        (b"1002:1639", "gfx1100"),
        (b"1002:164c", "gfx1100"),
        (b"1002:164d", "gfx1101"),
        (b"1002:164e", "gfx1101"),
        (b"1002:164f", "gfx1101"),
        (b"1002:1650", "gfx1102"),
        (b"1002:1651", "gfx1102"),
    ];
    let lower = |text: &[u8]| -> Vec<u8> {
        text.iter()
            .map(|byte| if byte.is_ascii_uppercase() { byte.to_ascii_lowercase() } else { *byte })
            .collect()
    };
    let wanted = lower(pci_id);
    // A substring match: the uevent line carries the id with its trailing
    // whitespace trimmed by the reader, but a caller's id may carry a prefix
    // ("pci:1002:1586:00").
    ENTRIES
        .iter()
        .find(|(id, _)| wanted.windows(id.len()).any(|part| part == *id))
        .map(|(_, arch)| *arch)
}

/// Strix Halo always has LPDDR5X. Strix Point ships with DDR5 or LPDDR5X, so
/// the part does not tell.
pub fn memory_type(target: &str) -> &'static str {
    if target == GFX1151 { "LPDDR5X (Unified)" } else { "Unified" }
}

/// What a machine with `arch` is called. The CPU model comes first, then the
/// GPU name; without either it is the GPU target alone.
pub fn product(arch: &[u8], gpu_name: &[u8], cpu_model: &[u8]) -> &'static str {
    match target(arch) {
        Some(GFX1151) => {
            let named = |name: &[u8]| contains_word(gpu_name, name);
            match model_number(cpu_model, b"Ryzen AI Max") {
                300..400 => STRIX_HALO,
                400..500 => GORGON_HALO,
                _ if named(b"Radeon 8060S") || named(b"Radeon 8050S") => STRIX_HALO,
                _ if named(b"Radeon 8065S") => GORGON_HALO,
                _ => "AMD RDNA 3.5 GPU (gfx1151)",
            }
        }
        // Radeon 890M and 880M ship in both, so the GPU name settles nothing.
        Some(GFX1150) => match model_number(cpu_model, b"Ryzen AI 9") {
            360..380 => "AMD Strix Point GPU (gfx1150, Radeon 890M/880M)",
            460..480 => "AMD Gorgon Point GPU (gfx1150, Radeon 890M/880M)",
            _ => "AMD RDNA 3.5 GPU (gfx1150)",
        },
        // The RDNA 3 and RDNA 4 parts the fork supports beside the RDNA 3.5
        // APUs: they run the same kernels, and the architecture alone names
        // them (no marketing table is kept for them).
        Some(arch) => match arch {
            "gfx1100" => "Detected supported AMD GPU (gfx1100)",
            "gfx1101" => "Detected supported AMD GPU (gfx1101)",
            "gfx1102" => "Detected supported AMD GPU (gfx1102)",
            "gfx1103" => "Detected supported AMD GPU (gfx1103)",
            "gfx1152" => "Detected supported AMD GPU (gfx1152)",
            "gfx1153" => "Detected supported AMD GPU (gfx1153)",
            "gfx1200" => "Detected supported AMD GPU (gfx1200)",
            "gfx1201" => "Detected supported AMD GPU (gfx1201)",
            "gfx1250" => "Detected supported AMD GPU (gfx1250)",
            _ => "Detected supported AMD GPU",
        },
        None => "unsupported AMD GPU",
    }
}
const STRIX_HALO: &str = "AMD Strix Halo GPU (gfx1151, Radeon 8060S/8050S)";
const GORGON_HALO: &str = "AMD Gorgon Halo GPU (gfx1151, Radeon 8065S)";

fn is_word(byte: Option<&u8>) -> bool {
    byte.is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
}

/// What follows `word` at the start of `text`, whatever its case.
fn after<'a>(text: &'a [u8], word: &[u8]) -> Option<&'a [u8]> {
    let (start, rest) = text.split_at_checked(word.len())?;
    start.eq_ignore_ascii_case(word).then_some(rest)
}

/// The rests of `text` that begin at the start of a word.
fn word_starts(text: &[u8]) -> impl Iterator<Item = &[u8]> {
    (0..text.len())
        .filter(|&start| start == 0 || !is_word(text.get(start - 1)))
        .map(|start| &text[start..])
}

fn contains_word(text: &[u8], word: &[u8]) -> bool {
    word_starts(text).any(|rest| after(rest, word).is_some_and(|rest| !is_word(rest.first())))
}

/// The three-digit model number behind `series`, such as 395 in "Ryzen AI
/// Max+ PRO 395"; 0 without one.
fn model_number(cpu_model: &[u8], series: &[u8]) -> u32 {
    word_starts(cpu_model)
        .find_map(|rest| {
            let mut rest = after(rest, series)?;
            rest = after(rest, b"+").unwrap_or(rest);
            rest = after(rest, b" ")?;
            for optional in [&b"PRO "[..], b"HX ", b"PRO "] {
                rest = after(rest, optional).unwrap_or(rest);
            }
            let (digits, rest) = rest.split_at_checked(3)?;
            if is_word(rest.first()) || !digits.iter().all(u8::is_ascii_digit) {
                return None;
            }
            Some(digits.iter().fold(0, |number, digit| number * 10 + u32::from(digit - b'0')))
        })
        .unwrap_or(0)
}
