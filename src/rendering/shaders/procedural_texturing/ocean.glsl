const int WAVE_TRAINS_COUNT = 5;
const float OCEAN_PI = 3.14159265358979323846;
const float OCEAN_GRAVITY = 9.81;
const float EXEMPLAR_FREQUENCY = 10.0;

uniform sampler2D u_exemplar_texture;
uniform float u_wave_wavelengths[WAVE_TRAINS_COUNT];
uniform float u_wave_orientations[WAVE_TRAINS_COUNT];
uniform float u_wave_profiles[WAVE_TRAINS_COUNT];
uniform samplerBuffer u_rotation_tile;
uniform samplerBuffer u_dir_ref_tile;
uniform samplerBuffer u_normal_samples;
uniform samplerBuffer u_vertices_normal;
uniform samplerBuffer u_edge_ref_vertices;
uniform usamplerBuffer u_vertex_uvs;
uniform float u_scale_tex_coords;
uniform float u_ocean_time;
uniform float u_ocean_time_scale;

// The program is drawn several times per frame, see Parameters.draw
const int PASS_SHADING = 0;    // final color
const int PASS_THICKNESS = 1;  // signed distances of all the intersections between the view ray and the mesh
const int PASS_BACKGROUND = 2; // environment map behind the mesh
uniform int u_pass;

struct OceanUV {
    uint samples[3];
    vec2 uvs[3];
    float distance_to_boundary[3];
};

struct OceanFootprint {
    vec2 uv;
    vec2 dx;
    vec2 dy;
};

struct OceanFP {
    uint samples[3];
    OceanFootprint fp[3];
    float distance_to_boundary[3];
};

struct OceanControlFields {
    float speed;
    float orientation;
    float frequency;
    float profile;
};

struct OceanWaveQuery {
    float wavelength;
    float orientation;
    float profile;
};

struct OceanTransformData {
    float intensity;
    mat3 transform;
};

struct OceanResult {
    vec3 displacement;
    vec2 slope; // slope of the wave along (tangent, bitangent)
    float sigma;
    vec2 G;
};

OceanUV loadOceanVertexUV(int vertex_id) {
    int base = vertex_id * 12;
    OceanUV vertex_uv;
    for (int tile = 0; tile < 3; ++tile) {
        vertex_uv.samples[tile] = texelFetch(u_vertex_uvs, base + tile).r;
        vertex_uv.uvs[tile] = vec2(
            uintBitsToFloat(texelFetch(u_vertex_uvs, base + 3 + tile * 2).r),
            uintBitsToFloat(texelFetch(u_vertex_uvs, base + 4 + tile * 2).r)
        ) * u_scale_tex_coords;
        vertex_uv.distance_to_boundary[tile] =
            uintBitsToFloat(texelFetch(u_vertex_uvs, base + 9 + tile).r);
    }
    return vertex_uv;
}

mat2 oceanRotate2D(float theta) {
    return mat2(cos(theta), sin(theta), -sin(theta), cos(theta));
}

mat3 oceanTranslate(vec2 offset) {
    return mat3(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        offset.x, offset.y, 1.0
    );
}

mat3 oceanRotate3D(float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return mat3(
        c, s, 0.0,
        -s, c, 0.0,
        0.0, 0.0, 1.0
    );
}

mat3 oceanScale(vec2 amount) {
    return mat3(
        amount.x, 0.0, 0.0,
        0.0, amount.y, 0.0,
        0.0, 0.0, 1.0
    );
}

vec2 oceanTransformPoint(vec2 point, mat3 transform) {
    return (transform * vec3(point, 1.0)).xy;
}

vec2 oceanTransformDirection(vec2 direction, mat3 transform) {
    return (transform * vec3(direction, 0.0)).xy;
}

OceanFootprint oceanTransformFootprint(OceanFootprint footprint, mat3 transform) {
    OceanFootprint result;
    result.uv = oceanTransformPoint(footprint.uv, transform);
    result.dx = oceanTransformDirection(footprint.dx, transform);
    result.dy = oceanTransformDirection(footprint.dy, transform);
    return result;
}

vec2 oceanHash(uint seed) {
    float id = float(seed);
    return fract(sin(vec2(id * 12.9898, id * 78.233)) * 43758.5453);
}

OceanControlFields oceanSampleControlFields(OceanWaveQuery query) {
    OceanControlFields fields;
    fields.speed = sqrt((query.wavelength * OCEAN_GRAVITY) / (2.0 * OCEAN_PI));
    fields.orientation = query.orientation;
    fields.frequency = 1.0 / max(query.wavelength, 0.0001);
    fields.profile = query.profile;
    return fields;
}

mat3 oceanWaveTransform(OceanControlFields fields, float time) {
    return oceanTranslate(vec2(
        fields.frequency * -fields.speed * time / EXEMPLAR_FREQUENCY,
        0.0
    ))
        * oceanRotate3D(fields.orientation)
        * oceanScale(vec2(fields.frequency))
        * oceanScale(vec2(1.0 / EXEMPLAR_FREQUENCY));
}

// Exemplar convention: moving along the wave direction, the phasor is (R, G) = A * (cos(phase), -sin(phase)).
// R is the height of the wave and G its horizontal displacement along the wave direction.
// wave_angle: angle between the tangent and the wave direction, for each patch.
// Returns the displacement along (tangent, bitangent, normal), in units of wavelength / (2 * PI).
vec3 oceanTileAndBlend(OceanFP ocean_fp, OceanTransformData transform_data, float wave_angle[3]) {
    vec3 displacement = vec3(0.0);
    float weight_sum = 0.0;

    for (int tile = 0; tile < 3; ++tile) {
        uint sample_id = ocean_fp.samples[tile];
        float weight = ocean_fp.distance_to_boundary[tile];
        if (weight <= 0.0) continue;
        OceanFootprint fp = oceanTransformFootprint(ocean_fp.fp[tile], transform_data.transform);
        fp.uv += oceanHash(sample_id);
#ifdef OCEAN_FRAGMENT_STAGE
        vec2 sample_value = textureGrad(u_exemplar_texture, fp.uv, fp.dx, fp.dy).rg;
#else
        // Always read the full resolution level. In a coarse mip level a wave is only a few texels long, and the
        // linear interpolation between these texels turns the orbit of the vertex into a polygon.
        // Waves that the mesh is too coarse to represent are faded out instead.
        float vertices_per_wave = 1.0 / max(length(fp.dx) * EXEMPLAR_FREQUENCY, 0.000001);
        vec2 sample_value = textureLod(u_exemplar_texture, fp.uv, 0.0).rg * smoothstep(2.0, 4.0, vertices_per_wave);
#endif
        displacement += weight * vec3(
            cos(wave_angle[tile]) * sample_value.g,
            sin(wave_angle[tile]) * sample_value.g,
            sample_value.r
        );
        weight_sum += weight;
    }

    return displacement * (transform_data.intensity / max(weight_sum, 0.000001));
}

#ifdef OCEAN_FRAGMENT_STAGE
float oceanGetSigma(OceanFootprint fp, float frequency, float profile) {
    float max_p = max(length(fp.dx), length(fp.dy));
    float x = clamp(max_p * frequency, 0.0, 1.0);
    float y = clamp(profile, 0.0, 1.0);
    float a = 0.0;
    float b = 0.2 * x;
    return (b - a) * y + a;
}
#endif

// footprint_scale: scale of the pixel footprint in the fragment shader, distance between two vertices (in UV units) in the vertex shader
OceanResult ocean(
    OceanUV ocean_uv,
    vec3 tangent,
    vec3 bitangent,
    vec3 normal,
    float footprint_scale,
    float time,
    bool compute_slope
) {
    time *= u_ocean_time_scale;

    OceanResult result;
    result.displacement = vec3(0.0);
    result.slope = vec2(0.0);
    result.sigma = 0.0;
    result.G = vec2(0.0);

    OceanFP ocean_fp;
    for (int tile = 0; tile < 3; ++tile) {
        ocean_fp.samples[tile] = ocean_uv.samples[tile];
        ocean_fp.distance_to_boundary[tile] = ocean_uv.distance_to_boundary[tile];
        ocean_fp.fp[tile].uv = ocean_uv.uvs[tile];
#ifdef OCEAN_FRAGMENT_STAGE
        if (compute_slope) {
            ocean_fp.fp[tile].dx = dFdx(footprint_scale * ocean_uv.uvs[tile]);
            ocean_fp.fp[tile].dy = dFdy(footprint_scale * ocean_uv.uvs[tile]);
        } else {
            ocean_fp.fp[tile].dx = vec2(1.0, 0.0);
            ocean_fp.fp[tile].dy = vec2(0.0, 1.0);
        }
#else
        ocean_fp.fp[tile].dx = vec2(footprint_scale, 0.0);
        ocean_fp.fp[tile].dy = vec2(0.0, footprint_scale);
#endif
    }

    vec3 edge_ref_tile[3];
    vec3 rotation_per_sample[3];
    vec3 normal_per_sample[3];
    float sum_distance = 0.0;
    for (int tile = 0; tile < 3; ++tile) {
        edge_ref_tile[tile] = texelFetch(u_dir_ref_tile, int(ocean_fp.samples[tile])).rgb;
        rotation_per_sample[tile] = texelFetch(u_rotation_tile, int(ocean_fp.samples[tile])).rgb;
        normal_per_sample[tile] = texelFetch(u_normal_samples, int(ocean_fp.samples[tile])).rgb;
        sum_distance += ocean_fp.distance_to_boundary[tile];
    }

    vec3 weights = vec3(
        ocean_fp.distance_to_boundary[0],
        ocean_fp.distance_to_boundary[1],
        ocean_fp.distance_to_boundary[2]
    ) / sum_distance;
    vec3 interpolated_rotation =
        weights.x * rotation_per_sample[0]
        + weights.y * rotation_per_sample[1]
        + weights.z * rotation_per_sample[2];

    float angle_per_sample[3]; 
    float u_axis_angle[3]; 
    for (int tile = 0; tile < 3; ++tile) {
        angle_per_sample[tile] = 0.0;
        vec3 u_axis = edge_ref_tile[tile];
        if (length(interpolated_rotation) > 0.0) {
            vec3 normal_sample = normalize(normal_per_sample[tile]);
            angle_per_sample[tile] = atan(
                dot(normal_sample, cross(edge_ref_tile[tile], interpolated_rotation)),
                dot(edge_ref_tile[tile], interpolated_rotation)
            );
            u_axis = interpolated_rotation;
        }
        u_axis_angle[tile] = atan(dot(bitangent, u_axis), dot(tangent, u_axis));
    }

    for (int tile = 0; tile < 3; ++tile) {
        mat2 rotation_transform = inverse(oceanRotate2D(angle_per_sample[tile]));
        ocean_fp.fp[tile].uv = rotation_transform * ocean_fp.fp[tile].uv;
        ocean_fp.fp[tile].dx = rotation_transform * ocean_fp.fp[tile].dx;
        ocean_fp.fp[tile].dy = rotation_transform * ocean_fp.fp[tile].dy;
    }

    for (int i = 0; i < WAVE_TRAINS_COUNT; ++i) {
        OceanWaveQuery query = OceanWaveQuery(
            u_wave_wavelengths[i],
            u_wave_orientations[i],
            u_wave_profiles[i]
        );
        if (query.profile <= 0.0) continue;

        OceanControlFields fields = oceanSampleControlFields(query);
        OceanTransformData transform_data = OceanTransformData(
            fields.profile,
            oceanWaveTransform(fields, time)
        );
        float wave_angle[3];
        for (int tile = 0; tile < 3; ++tile) {
            wave_angle[tile] = u_axis_angle[tile] - query.orientation;
        }
        vec3 G = oceanTileAndBlend(ocean_fp, transform_data, wave_angle);
        float magnitude = length(G);
        if (magnitude < 0.000001) continue;
        G *= tanh(magnitude) / magnitude;
        result.G = vec2(G.z, length(G.xy));

        if (compute_slope) {
            // Along the wave, the derivative of a phasor is the same phasor rotated by a quarter turn. The slope of
            // the displaced surface is then a function of G only. Do not use dFdx/dFdy of a height here: UVs and patch
            // weights are interpolated linearly in each triangle, so their derivatives jump from a triangle to the next.
            result.slope += G.xy / (1.0 - G.z);
#ifdef OCEAN_FRAGMENT_STAGE
            result.sigma += oceanGetSigma(ocean_fp.fp[0], fields.frequency, fields.profile);
#endif
        } else {
            // The wavelength is given in scaled UV units, the displacement is applied in world units.
            result.displacement += (tangent * G.x + bitangent * G.y + normal * G.z)
                * query.wavelength / (2.0 * OCEAN_PI * max(u_scale_tex_coords, 0.001));
        }
    }

    return result;
}
