# fyrox-gfx

Graphics effects for games on Hydroxus that live outside the engine core: ray-traced shadows,
area lights, glass, reflections, temporal anti-aliasing, grass, and the switches for
[Yoctite and Candelite](https://github.com/d4140n-4h3-1/yoctite-candelite) (virtualized
geometry and global illumination).

The crate is a plugin. Add `GraphicsEffects` to the executor beside the game's own plugin,
and turn effects on or off with its builder methods. It works with either engine backend,
OpenGL or wgpu (Vulkan), and uses whichever one the game was built with. The ray-traced
effects need wgpu and the `raytracing` feature.

## Using it

```toml
[dependencies]
fyrox-gfx = { git = "https://github.com/d4140n-4h3-1/Hydroxus.git", branch = "vulkan", features = ["raytracing"] }
```

Take `fyrox` from the same branch so that Cargo resolves a single engine.

```rust
let effects = fyrox_gfx::GraphicsEffects::default()
    .with_anti_aliasing(fyrox_gfx::AntiAliasing { fxaa: true, temporal: true })
    .with_ray_traced_shadows(fyrox_gfx::RayTracedShadows {
        sun_angular_radius: 0.35,
        ..Default::default()
    })
    .with_candelite(); // Yoctite + Candelite, where the card can run them

executor.add_plugin(effects);
executor.add_plugin(MyGame::default());
```

## Effects

| Module | What it does | Default |
| --- | --- | --- |
| `refraction` | Glass that bends and tints what is behind it (`GlassMaterial`, `replace_materials`) | Used per material |
| `shadows` | Softer shadow-map edges (`SoftShadows`), shadow maps kept only for the lights nearest the camera (`ShadowBudget`), and the same budget for the lights themselves (`LightBudget`) | Soft shadows and shadow budget on; light budget off |
| `antialiasing`, `temporal` | Temporal anti-aliasing, or the renderer's FXAA | TAA on |
| `occlusion` | How far ambient occlusion reaches | On, at engine strength |
| `reflections` | Screen-space reflections, ray-marched against the depth buffer | Off |
| `distance_blur` | Blurs distant sub-pixel detail so it stops crawling in motion | Off |
| `double_sided` | Surfaces seen from both sides (`make_double_sided`) | Used per mesh |
| `moving` | What moves in the scene, so that TAA leaves no ghost behind it | Used per frame |
| `raytraced_shadows` * | Every light's shadows traced with ray-query hardware, soft or hard, through alpha-tested cutouts; falls back to shadow maps without the hardware | Off |
| `raytraced_shadows` (`BakedSun`) * | The sun's shadows baked into depth maps along its path over the day (`SunPath`, set by the game), blended from the two nearest; traced only near the eye, where things sway | Off |
| `area_lights` * | Glowing rectangles that light what is round them, with soft traced shadows | Off until set |
| `grass` * | Grass-card clumps around the eye drawn straight into the G-Buffer in one instanced draw | Off |
| `yoctite` * | The scene's meshes drawn as Yoctite clusters at the level of detail they need; optionally lit by Candelite | Off |
| `support` * | Checks once at startup whether the card can run Yoctite and Candelite, and turns them off (with a log line) if not | Automatic |

\* needs the `raytracing` feature.

### Builder methods

- **Turning things on:** `with_ray_traced_shadows` (`RayTracedShadows::hard()` for sharp
  edges), `with_baked_sun` (with it), `with_reflections`, `with_distance_blur`, `with_grass`, `with_yoctite`,
  `with_candelite`, `with_candelite_strength`.
- **Settings and turning things off:** `with_soft_shadows` / `without_soft_shadows`,
  `with_shadow_budget` / `without_shadow_budget`, `with_light_budget` /
  `without_light_budget`, `with_ambient_occlusion` / `without_ambient_occlusion`,
  `with_anti_aliasing` / `without_anti_aliasing`.
- **Debug views:** `with_yoctite_view` (each cluster in its own colour),
  `with_yoctite_view_on_cpu`, `with_candelite_view` (what Candelite's rays see),
  `with_candelite_light_view`.

## Example

```sh
cargo run --example glass                                     # wgpu (Vulkan)
cargo run --example glass --features fyrox/backend_opengl     # OpenGL
```

A glass ball and a glass pane in front of a row of coloured blocks.

## History

fyrox-gfx started in its own repository,
[d4140n-4h3-1/fyrox-gfx](https://github.com/d4140n-4h3-1/fyrox-gfx), which is now archived.
It lives here so that it builds against the engine in the same commit.

## License

MIT, see [LICENSE.md](LICENSE.md).
