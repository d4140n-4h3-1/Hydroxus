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
// stopped it. A thread a word; the map is baked a tile at a time, TILE texels square, so many
// tiles a frame, from a list: the whole map's in turn, or those something changed in.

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
    tiles: u32,
    pad0: u32,
    pad1: u32,
};

// A tile's texels across and down, and the workgroups of 8 by 8 words a tile takes.
const TILE: u32 = 16u;
const GROUPS_ACROSS: u32 = 1u;
const GROUPS_PER_TILE: u32 = 2u;

@group(0) @binding(0) var sceneGeometry: acceleration_structure;
@group(0) @binding(1) var maps: texture_storage_2d_array<r32uint, write>;
@group(0) @binding(2) var<storage, read> sunMaps: array<SunMap>;
@group(0) @binding(3) var<uniform> bake: Bake;
// The tiles to bake: each the index of one, row by row of tiles across the map.
@group(0) @binding(7) var<storage, read> tiles: array<u32>;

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
fn bake_tiles(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {
    let job = group.y * 65535u + group.x;
    let which = job / GROUPS_PER_TILE;
    if (which >= bake.tiles) {
        return;
    }
    let map = sunMaps[bake.layer];
    let size = vec2u(map.scale.zw);
    let across = (size.x + TILE - 1u) / TILE;
    let tile = tiles[which];
    let within = job % GROUPS_PER_TILE;
    let word = (tile % across) * (TILE / 2u) + (within % GROUPS_ACROSS) * 8u + local.x;
    let row = (tile / across) * TILE + (within / GROUPS_ACROSS) * 8u + local.y;
    if (word >= size.x / 2u || row >= size.y) {
        return;
    }
    let along_v = map.v.w + f32(row) * map.scale.y;
    var packed = 0u;
    for (var k = 0u; k < 2u; k++) {
        let along_u = map.u.w + f32(word * 2u + k) * map.scale.x;
        let start = map.origin.xyz + map.u.xyz * along_u + map.v.xyz * along_v;
        packed |= first_solid(start, map.d.xyz, map.origin.w) << (16u * k);
    }
    textureStore(maps, vec2u(word, row), bake.layer, vec4u(packed, 0u, 0u, 0u));
}
