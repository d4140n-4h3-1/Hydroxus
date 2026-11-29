enable wgpu_ray_query;

// The sun's shadows baked: a depth map of the scene as seen along one direction of the light,
// traced rather than drawn (see `SunBake`).
//
// Each texel of the map sends a ray along the light's direction from a plane above the whole of
// the baked region, and keeps how far it went before something solid stopped it - a cutout (a
// leaf, a needle) only where its mask is solid, as the shadow rays have it, so a crown thinned by
// autumn is as thin in its baked shadow. Glass lets the ray through. A pixel later lies in this
// direction's shadow if it is further along the ray of its texel than what stopped it.
//
// Two texels share a word of the map, as 16-bit fractions of the ray's reach: 65535 where nothing
// stopped it. A thread a word; rows of the map are baked a few at a time, frame by frame.

struct SunMap {
    // Where the plane the rays start from is, and how far a ray reaches.
    origin: vec4f,
    // Across the map, and where its first texel's middle is along that, in meters.
    u: vec4f,
    // Down the map, and the same.
    v: vec4f,
    // The direction the light travels, and nothing.
    d: vec4f,
    // Meters a texel across and down, texels across (even) and down.
    scale: vec4f,
};

// How many cutout triangles a ray asks about, at most: past them, the next stops it. Light
// hardly gets through so many layers of leaves.
const MOST_CUTOUTS: u32 = 32u;

struct Bake {
    layer: u32,
    firstRow: u32,
    rows: u32,
    pad: u32,
};

@group(0) @binding(0) var sceneGeometry: acceleration_structure;
@group(0) @binding(1) var maps: texture_storage_2d_array<r32uint, write>;
@group(0) @binding(2) var<storage, read> sunMaps: array<SunMap>;
@group(0) @binding(3) var<uniform> bake: Bake;

// How far along `direction` from `origin` the first solid thing is, as a 16-bit fraction of
// `reach`: 65535 where there is nothing.
fn first_solid(origin: vec3f, direction: vec3f, reach: f32) -> u32 {
    var query: ray_query;
    rayQueryInitialize(&query, sceneGeometry, RayDesc(0u, 0xFFu, 0.0, reach, origin, direction));
    var cutouts = 0u;
    while (rayQueryProceed(&query)) {
        let candidate = rayQueryGetCandidateIntersection(&query);
        let data = candidate.instance_custom_data;
        // Glass lets the light through; a cutout stops it where it is solid - or, past
        // MOST_CUTOUTS of them, wherever: a low sun's ray across a forest crosses crown after
        // crown, and asked about every card, a row of such rays took tens of milliseconds.
        if ((data & CUTOUT_BIT) != 0u) {
            cutouts++;
            if (cutouts > MOST_CUTOUTS || cutout_blocks(data, candidate.primitive_index, candidate.barycentrics)) {
                rayQueryConfirmIntersection(&query);
            }
        }
    }
    let hit = rayQueryGetCommittedIntersection(&query);
    if (hit.kind == RAY_QUERY_INTERSECTION_NONE) {
        return 65535u;
    }
    return min(u32(hit.t / reach * 65535.0), 65534u);
}

@compute @workgroup_size(8, 8)
fn bake_rows(@builtin(global_invocation_id) id: vec3u) {
    let map = sunMaps[bake.layer];
    let words = u32(map.scale.z) / 2u;
    let row = bake.firstRow + id.y;
    if (id.x >= words || id.y >= bake.rows || row >= u32(map.scale.w)) {
        return;
    }
    let along_v = map.v.w + f32(row) * map.scale.y;
    var packed = 0u;
    for (var k = 0u; k < 2u; k++) {
        let along_u = map.u.w + f32(id.x * 2u + k) * map.scale.x;
        let start = map.origin.xyz + map.u.xyz * along_u + map.v.xyz * along_v;
        packed |= first_solid(start, map.d.xyz, map.origin.w) << (16u * k);
    }
    textureStore(maps, vec2u(id.x, row), bake.layer, vec4u(packed, 0u, 0u, 0u));
}
