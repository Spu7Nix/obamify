// All invocations in a sweep use the same translation. Its chosen coordinate
// toggles the mask bit, so a destination can never be another pair's origin.
// The translation is injective, giving every pair exclusive access to both IDs.
struct Sweep {
    delta: vec2<i32>,
    mask: vec2<u32>,
    selected: u32,
    side: u32,
    proximity: u32,
    _pad: u32,
}

// Each source holds packed RGB and its original (x, y). The destination's
// high byte stores the per-cell color weight (255 for a custom target).
@group(0) @binding(0) var<storage, read> source: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> dest: array<u32>;
@group(0) @binding(2) var<storage, read_write> ids: array<u32>;
@group(0) @binding(3) var<uniform> sweep: Sweep;

fn score(pixel: vec2<u32>, goal: u32, at: vec2<i32>) -> i64 {
    let c = pixel.x;
    let dr = i32(c & 255u) - i32(goal & 255u);
    let dg = i32((c >> 8u) & 255u) - i32((goal >> 8u) & 255u);
    let db = i32(c >> 16u) - i32((goal >> 16u) & 255u);
    let color = (dr * dr + dg * dg + db * db) * i32(goal >> 24u);
    let dx = i32(pixel.y & 65535u) - at.x;
    let dy = i32(pixel.y >> 16u) - at.y;
    let d = i64(dx * dx + dy * dy) * i64(sweep.proximity);
    return i64(color) + d * d;
}

@compute @workgroup_size(16, 8)
fn improve(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = sweep.side;
    if (id.x >= n || id.y >= n) { return; }
    let bits = id.xy & sweep.mask;
    if ((bits.x | bits.y) != sweep.selected) { return; }
    let p = vec2<i32>(id.xy);
    let q = p + sweep.delta;
    if (q.x < 0 || q.y < 0 || q.x >= i32(n) || q.y >= i32(n)) { return; }

    let i = id.y * n + id.x;
    let j = u32(q.y) * n + u32(q.x);
    let a = ids[i];
    let b = ids[j];
    let ca = source[a];
    let cb = source[b];
    let ta = dest[i];
    let tb = dest[j];
    if (score(cb, ta, p) + score(ca, tb, q) < score(ca, ta, p) + score(cb, tb, q)) {
        ids[i] = b;
        ids[j] = a;
    }
}
