//! SM120 special function instructions.

const ONE: i64 = 1 << 23;
const NAN: u32 = 0x7fff_ffff;

// RSQ64H reads and writes only the high word of a double. SM120 flushes
// subnormals to signed zero before taking the reciprocal square root.
pub(super) fn rsq64h(high: u32) -> u32 {
    let input = f64::from_bits(u64::from(high) << 32);
    if input.is_subnormal() || input == 0.0 {
        return (high & 0x8000_0000) | 0x7ff0_0000;
    }
    if input.is_nan() || input < 0.0 {
        return NAN;
    }
    // Subsequent DFMAs refine this seed.
    (input.sqrt().recip().to_bits() >> 32) as u32
}

// Rounding a host EX2 or LG2 to nearest changes the half-way cases that
// CUDA's narrow math corrects with HFMA2. Evaluate the mantissa in fixed
// point, then discard low bits as on GB202.
// The 17-bit centered fraction has a truncated square. Keep columns 19 and
// above of the unsigned partial products, including doubled cross products.
// The sign term uses the low two bits for negative offsets only.
fn square(x: i64) -> i64 {
    let u = x & 0xffff;
    let mut sum = if x < 0 { (1 << 15) - u } else { -(u & 3) };
    for i in 10..16 {
        if u & (1 << i) != 0 {
            sum += 1 << (2 * i - 17);
            sum += ((u & ((1 << i) - 1)) >> (18 - i)) << 2;
        }
    }
    sum
}

type Coefficients = [(i32, i32, i32); 64];

fn polynomial(table: &Coefficients, fraction: i64) -> i64 {
    let (a, b, c) = table[(fraction >> 17) as usize];
    let x = (fraction & 0x1ffff) - 0x10000;
    (i64::from(a) << 14) + i64::from(b) * x + i64::from(c) * square(x)
}

pub(super) fn exp2(value: f32) -> u32 {
    if value.is_nan() {
        return NAN;
    }
    if value < -126.0 {
        return 0;
    }
    if value >= 128.0 {
        return f32::INFINITY.to_bits();
    }
    // The input is truncated to 23 fraction bits. Negative non-integral
    // inputs use the one's complement of the magnitude's fraction.
    let fixed = (value * ONE as f32) as i64;
    let fraction = fixed & (ONE - 1);
    let fraction = fraction - i64::from(fixed < 0 && fraction != 0);
    let significand = (polynomial(&EX2, fraction) + 8072) >> 17;
    (((126 + (fixed >> 23)) << 23) + significand) as u32
}

pub(super) fn log2(value: f32) -> u32 {
    // The raw instruction flushes subnormals. Non-FTZ PTX emits its own
    // normalization before MUFU and exponent correction afterwards.
    if value.abs() < f32::MIN_POSITIVE {
        return f32::NEG_INFINITY.to_bits();
    }
    if value.is_nan() || value < 0.0 {
        return NAN;
    }
    if value == f32::INFINITY {
        return value.to_bits();
    }
    if value == 1.0 {
        return 0;
    }

    let bits = i64::from(value.to_bits());
    let exponent = (bits >> 23) - 127;
    let fraction = polynomial(&LG2, bits & (ONE - 1));
    let fixed = (exponent << 36) + ((fraction + 3348) >> 4);
    // Normalize a one's-complement magnitude with 36 fractional bits.
    let magnitude = if fixed < 0 { !fixed } else { fixed } as u64;
    let leading = 63 - magnitude.leading_zeros();
    let mantissa = (magnitude << (63 - leading)) >> 40;
    ((u32::from(fixed < 0)) << 31) | ((leading + 127 - 36) << 23) | (mantissa as u32 & 0x7fffff)
}

// Measured on GB202 using direct ex2.approx.ftz.f32 and lg2.approx.ftz.f32.
// Sweep i in 0..2^23 at x=i/2^23 for EX2 and x=1+i/2^23 and x/2 for LG2.
// Fit each 2^17-input interval to a quadratic in the centered fraction,
// quantize (constant, linear, quadratic) at (26, 23, 23) fractional bits,
// then constrain the common rounding biases against the output intervals.
const EX2: Coefficients = [
    (67473267, 91346, 494),
    (68207999, 92341, 501),
    (68950737, 93346, 506),
    (69701561, 94363, 511),
    (70460561, 95390, 518),
    (71227829, 96429, 521),
    (72003447, 97479, 527),
    (72787515, 98540, 532),
    (73580115, 99613, 541),
    (74381351, 100698, 546),
    (75191311, 101795, 551),
    (76010089, 102903, 559),
    (76837787, 104024, 564),
    (77674497, 105156, 568),
    (78520313, 106301, 577),
    (79375345, 107459, 583),
    (80239685, 108629, 589),
    (81113437, 109812, 596),
    (81996707, 111008, 600),
    (82889591, 112217, 609),
    (83792199, 113439, 615),
    (84704637, 114674, 622),
    (85627011, 115923, 627),
    (86559429, 117185, 633),
    (87501997, 118461, 641),
    (88454833, 119751, 647),
    (89418041, 121055, 655),
    (90391743, 122373, 661),
    (91376041, 123706, 670),
    (92371061, 125053, 677),
    (93376913, 126414, 686),
    (94393725, 127791, 691),
    (95421605, 129183, 699),
    (96460681, 130589, 705),
    (97511065, 132011, 715),
    (98572893, 133449, 721),
    (99646279, 134902, 730),
    (100731355, 136371, 739),
    (101828247, 137856, 748),
    (102937087, 139357, 753),
    (104057997, 140875, 763),
    (105191111, 142409, 773),
    (106336571, 143959, 779),
    (107494501, 145527, 787),
    (108665039, 147112, 796),
    (109848321, 148714, 806),
    (111044493, 150333, 813),
    (112253687, 151970, 822),
    (113476049, 153625, 833),
    (114711721, 155298, 842),
    (115960853, 156989, 849),
    (117223585, 158698, 858),
    (118500061, 160426, 870),
    (119790447, 162173, 877),
    (121094877, 163939, 887),
    (122413515, 165724, 896),
    (123746507, 167529, 909),
    (125094019, 169353, 917),
    (126456207, 171197, 925),
    (127833221, 173062, 938),
    (129225237, 174946, 946),
    (130632403, 176851, 959),
    (132054897, 178777, 969),
    (133492881, 180724, 980),
];

const LG2: Coefficients = [
    (753451, 187634, -1454),
    (2242982, 184770, -1410),
    (3709948, 181990, -1370),
    (5155014, 179294, -1330),
    (6578829, 176676, -1292),
    (7982006, 174134, -1254),
    (9365140, 171664, -1220),
    (10728787, 169264, -1184),
    (12073499, 166928, -1152),
    (13399785, 164658, -1118),
    (14708152, 162448, -1088),
    (15999073, 160296, -1060),
    (17273012, 158200, -1036),
    (18530399, 156160, -1008),
    (19771667, 154170, -982),
    (20997224, 152230, -958),
    (22207457, 150340, -932),
    (23402751, 148494, -910),
    (24583473, 146694, -890),
    (25749960, 144938, -866),
    (26902571, 143222, -850),
    (28041611, 141548, -828),
    (29167409, 139912, -808),
    (30280270, 138312, -792),
    (31380478, 136750, -770),
    (32468329, 135222, -754),
    (33544090, 133728, -736),
    (34608033, 132266, -722),
    (35660410, 130836, -708),
    (36701469, 129436, -692),
    (37731454, 128066, -678),
    (38750594, 126726, -662),
    (39759125, 125412, -652),
    (40757252, 124126, -638),
    (41745193, 122866, -622),
    (42723163, 121630, -614),
    (43691344, 120420, -600),
    (44649938, 119234, -586),
    (45599145, 118070, -578),
    (46539127, 116930, -566),
    (47470068, 115812, -552),
    (48392149, 114714, -542),
    (49305528, 113636, -532),
    (50210376, 112580, -524),
    (51106841, 111542, -514),
    (51995085, 110522, -506),
    (52875253, 109522, -498),
    (53747488, 108540, -488),
    (54611932, 107576, -476),
    (55468731, 106628, -468),
    (56318020, 105696, -464),
    (57159914, 104782, -454),
    (57994554, 103882, -446),
    (58822059, 102998, -438),
    (59642555, 102128, -432),
    (60456149, 101274, -422),
    (61262971, 100434, -418),
    (62063117, 99608, -408),
    (62856710, 98794, -402),
    (63643852, 97994, -398),
    (64424641, 97206, -390),
    (65199187, 96432, -384),
    (65967585, 95670, -378),
    (66729932, 94920, -372),
];
