(
    name: "HdrMap",
    resources: [
        (
            name: "hdrSampler",
            kind: Texture(kind: Sampler2D, fallback: White),
            binding: 0
        ),
        (
            name: "lumSampler",
            kind: Texture(kind: Sampler2D, fallback: White),
            binding: 1
        ),
        (
            name: "bloomSampler",
            kind: Texture(kind: Sampler2D, fallback: White),
            binding: 2
        ),
        (
            name: "colorMapSampler",
            kind: Texture(kind: Sampler3D, fallback: White),
            binding: 3
        ),
        (
            name: "properties",
            kind: PropertyGroup([
                (name: "worldViewProjection", kind: Matrix4()),
                (name: "useColorGrading", kind: Bool()),
                (name: "minLuminance", kind: Float()),
                (name: "maxLuminance", kind: Float()),
                (name: "autoExposure", kind: Bool()),
                (name: "fixedExposure", kind: Float()),
                (name: "useAgx", kind: Bool()),
            ]),
            binding: 0
        ),
    ],
    passes: [
        (
            name: "Primary",

            draw_parameters: DrawParameters(
                cull_face: None,
                color_write: ColorMask(
                    red: true,
                    green: true,
                    blue: true,
                    alpha: true,
                ),
                depth_write: false,
                stencil_test: None,
                depth_test: None,
                blend: None,
                stencil_op: StencilOp(
                    fail: Keep,
                    zfail: Keep,
                    zpass: Keep,
                    write_mask: 0xFFFF_FFFF,
                ),
                scissor_box: None
            ),

            vertex_shader:
                r#"
                    struct VertexInput {
                        @location(0) vertexPosition: vec3f,
                        @location(1) vertexTexCoord: vec2f,
                    };

                    struct VertexOutput {
                        @builtin(position) position: vec4f,
                        @location(0) texCoord: vec2f,
                    };

                    @vertex fn vs_main(input: VertexInput) -> VertexOutput {
                        var output: VertexOutput;
                        output.texCoord = input.vertexTexCoord;
                        output.position = properties.worldViewProjection * vec4f(input.vertexPosition, 1.0);
                        return output;
                    }
                "#,

            fragment_shader:
                r#"
                    fn ColorGrading(color: vec3f) -> vec3f {
                        const lutSize: f32 = 16.0;
                        const a: f32 = (lutSize - 1.0) / lutSize;
                        const b: f32 = 1.0 / (2.0 * lutSize);
                        let scale = vec3f(a);
                        let offset = vec3f(b);
                        return textureSample(colorMapSampler_tex, colorMapSampler_samp, scale * color + offset).rgb;
                    }

                    // Narkowicz 2015, "ACES Filmic Tone Mapping Curve"
                    fn TonemapACES(x: f32) -> f32 {
                        const a: f32 = 2.51;
                        const b: f32 = 0.03;
                        const c: f32 = 2.43;
                        const d: f32 = 0.59;
                        const e: f32 = 0.14;
                        return (x * (a * x + b)) / (x * (c * x + d) + e);
                    }

                    // AgX (Troy Sobotka), as Blender 4's view transform: in Rec.2020, each channel
                    // inset toward white, its log2 over 16.5 stops (Blender's -12.47 to 4.03 about
                    // 0.18), a sigmoid (the polynomial fit of Blender's), then out again. Linear
                    // sRGB in and out.
                    fn TonemapAgX(linear: vec3f) -> vec3f {
                        let srgbToRec2020 = mat3x3f(
                            vec3f(0.6274, 0.0691, 0.0164),
                            vec3f(0.3293, 0.9195, 0.0880),
                            vec3f(0.0433, 0.0113, 0.8956));
                        let rec2020ToSrgb = mat3x3f(
                            vec3f(1.6605, -0.1246, -0.0182),
                            vec3f(-0.5876, 1.1329, -0.1006),
                            vec3f(-0.0728, -0.0083, 1.1187));
                        let inset = mat3x3f(
                            vec3f(0.856627153315983, 0.137318972929847, 0.11189821299995),
                            vec3f(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
                            vec3f(0.0482516061458583, 0.101439036467562, 0.811302368396859));
                        let outset = mat3x3f(
                            vec3f(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
                            vec3f(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
                            vec3f(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
                        let minEv = -12.47393;
                        let maxEv = 4.026069;
                        var c = inset * (srgbToRec2020 * linear);
                        c = clamp((log2(max(c, vec3f(1e-10))) - vec3f(minEv)) / (maxEv - minEv), vec3f(0.0), vec3f(1.0));
                        let x2 = c * c;
                        let x4 = x2 * x2;
                        c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - vec3f(0.00232);
                        c = outset * c;
                        c = pow(max(c, vec3f(0.0)), vec3f(2.2));
                        return clamp(rec2020ToSrgb * c, vec3f(0.0), vec3f(1.0));
                    }

                    @fragment fn fs_main(@location(0) texCoord: vec2f) -> @location(0) vec4f {
                        let hdrColor = textureSample(hdrSampler_tex, hdrSampler_samp, texCoord) + textureSample(bloomSampler_tex, bloomSampler_samp, texCoord);

                        var Yxy = S_ConvertRgbToYxy(hdrColor.rgb);

                        var lp: f32;
                        if (properties.autoExposure != 0u) {
                            let avgLum = textureSample(lumSampler_tex, lumSampler_samp, vec2f(0.5, 0.5)).r;
                            let clampedAvgLum = clamp(avgLum, properties.minLuminance, properties.maxLuminance);
                            lp = Yxy.x / (9.6 * clampedAvgLum + 0.0001);
                        } else {
                            lp = Yxy.x * properties.fixedExposure;
                        }

                        var ldrColor: vec4f;
                        if (properties.useAgx != 0u) {
                            // The exposure as a factor on the colour, then each channel mapped.
                            let exposure = lp / max(Yxy.x, 1e-8);
                            ldrColor = vec4f(TonemapAgX(max(hdrColor.rgb, vec3f(0.0)) * exposure), hdrColor.a);
                        } else {
                            Yxy.x = TonemapACES(lp);
                            ldrColor = vec4f(S_ConvertYxyToRgb(Yxy), hdrColor.a);
                        }

                        if (properties.useColorGrading != 0u) {
                            return vec4f(ColorGrading(S_LinearToSRGB(ldrColor).rgb), ldrColor.a);
                        } else {
                            return S_LinearToSRGB(ldrColor);
                        }
                    }
                "#,
        )
    ]
)
