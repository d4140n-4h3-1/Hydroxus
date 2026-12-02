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
                    layout (location = 0) in vec3 vertexPosition;
                    layout (location = 1) in vec2 vertexTexCoord;

                    out vec2 texCoord;

                    void main()
                    {
                        texCoord = vertexTexCoord;
                        gl_Position = properties.worldViewProjection * vec4(vertexPosition, 1.0);
                    }
                "#,

            fragment_shader:
                r#"
                    in vec2 texCoord;

                    out vec4 outLdrColor;

                    vec3 ColorGrading(vec3 color) {
                        const float lutSize = 16.0;
                        const float a = (lutSize - 1.0) / lutSize;
                        const float b = 1.0 / (2.0 * lutSize);
                        vec3 scale = vec3(a);
                        vec3 offset = vec3(b);
                        return texture(colorMapSampler, scale * color + offset).rgb;
                    }

                    // Narkowicz 2015, "ACES Filmic Tone Mapping Curve"
                    float TonemapACES(float x) {
                        const float a = 2.51;
                        const float b = 0.03;
                        const float c = 2.43;
                        const float d = 0.59;
                        const float e = 0.14;
                        return (x * (a * x + b)) / (x * (c * x + d) + e);
                    }

                    // AgX (Troy Sobotka), as Blender 4's view transform; see the wgpu shader.
                    vec3 TonemapAgX(vec3 linear) {
                        const mat3 srgbToRec2020 = mat3(
                            vec3(0.6274, 0.0691, 0.0164),
                            vec3(0.3293, 0.9195, 0.0880),
                            vec3(0.0433, 0.0113, 0.8956));
                        const mat3 rec2020ToSrgb = mat3(
                            vec3(1.6605, -0.1246, -0.0182),
                            vec3(-0.5876, 1.1329, -0.1006),
                            vec3(-0.0728, -0.0083, 1.1187));
                        const mat3 inset = mat3(
                            vec3(0.856627153315983, 0.137318972929847, 0.11189821299995),
                            vec3(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
                            vec3(0.0482516061458583, 0.101439036467562, 0.811302368396859));
                        const mat3 outset = mat3(
                            vec3(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
                            vec3(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
                            vec3(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
                        const float minEv = -12.47393;
                        const float maxEv = 4.026069;
                        vec3 c = inset * (srgbToRec2020 * linear);
                        c = clamp((log2(max(c, vec3(1e-10))) - minEv) / (maxEv - minEv), 0.0, 1.0);
                        vec3 x2 = c * c;
                        vec3 x4 = x2 * x2;
                        c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - 0.00232;
                        c = outset * c;
                        c = pow(max(c, vec3(0.0)), vec3(2.2));
                        return clamp(rec2020ToSrgb * c, 0.0, 1.0);
                    }

                    void main() {
                        vec4 hdrColor = texture(hdrSampler, texCoord) + texture(bloomSampler, texCoord);

                        vec3 Yxy = S_ConvertRgbToYxy(hdrColor.rgb);

                        float lp;
                        if (properties.autoExposure) {
                            float avgLum = texture(lumSampler, vec2(0.5, 0.5)).r;
                            float clampedAvgLum = clamp(avgLum, properties.minLuminance, properties.maxLuminance);
                            lp = Yxy.x / (9.6 * clampedAvgLum + 0.0001);
                        } else {
                            lp = Yxy.x * properties.fixedExposure;
                        }

                        vec4 ldrColor;
                        if (properties.useAgx) {
                            float exposure = lp / max(Yxy.x, 1e-8);
                            ldrColor = vec4(TonemapAgX(max(hdrColor.rgb, vec3(0.0)) * exposure), hdrColor.a);
                        } else {
                            Yxy.x = TonemapACES(lp);
                            ldrColor = vec4(S_ConvertYxyToRgb(Yxy), hdrColor.a);
                        }

                        if (properties.useColorGrading) {
                            outLdrColor = vec4(ColorGrading(S_LinearToSRGB(ldrColor).rgb), ldrColor.a);
                        } else {
                            outLdrColor = S_LinearToSRGB(ldrColor);
                        }
                    }
                "#,
        )
    ]
)