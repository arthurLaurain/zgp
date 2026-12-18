const int WAVE_TRAINS_COUNT = 5;
const float OCEAN_PI = 3.14159265358979323846;
const float OCEAN_GRAVITY = 9.81;
const float EXEMPLAR_FREQUENCY = 10.0;

uniform sampler2D u_exemplar_texture;
uniform float u_ocean_time;
uniform float u_wave_wavelengths[WAVE_TRAINS_COUNT];
uniform float u_wave_orientations[WAVE_TRAINS_COUNT];
uniform float u_wave_profiles[WAVE_TRAINS_COUNT];

struct VertexUV {
    uint samples[3];
    vec2 uvs[3];
    float distance_to_boundary[3];
};

struct control_fields {
    float speed;
    float orientation;
    float frequency;
    float profile;
};

struct wave_train_query {
    float wavelength;
    float orientation;
    float profile;
};

struct TB_transform_data {
    float intensity;
    mat3 transform;
};

mat3 translate(vec2 offset) {
    return mat3(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        offset.x, offset.y, 1.0
    );
}

mat3 rotate(float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return mat3(
        c, s, 0.0,
        -s, c, 0.0,
        0.0, 0.0, 1.0
    );
}

mat3 scale(vec2 amount) {
    return mat3(
        amount.x, 0.0, 0.0,
        0.0, amount.y, 0.0,
        0.0, 0.0, 1.0
    );
}

vec2 hash(uint seed) {
    float id = float(seed);
    return fract(sin(vec2(id * 12.9898, id * 78.233)) * 43758.5453);
}

control_fields sample_control_fields(wave_train_query query) {
    control_fields fields;
    fields.speed = sqrt((query.wavelength * OCEAN_GRAVITY) / (2.0 * OCEAN_PI));
    fields.orientation = query.orientation;
    fields.frequency = 1.0 / max(query.wavelength, 0.0001);
    fields.profile = query.profile;
    return fields;
}

mat3 waveTransform(control_fields fields, float time) {
    return translate(vec2(
        fields.frequency * -fields.speed * time / EXEMPLAR_FREQUENCY,
        0.0
    ))
        * rotate(fields.orientation)
        * scale(vec2(fields.frequency))
        * scale(vec2(1.0 / EXEMPLAR_FREQUENCY));
}

vec2 TB_tiling_and_blending(
    VertexUV vertex_uv,
    TB_transform_data transform_data
) {
    vec2 displacement = vec2(0.0);
    float weight_sum = 0.0;

    for (int tile = 0; tile < 3; ++tile) {
        uint sample_id = vertex_uv.samples[tile];
        if (sample_id == 0xffffffffu) continue;

        float weight = max(vertex_uv.distance_to_boundary[tile], 0.0);
        vec2 uv = (transform_data.transform * vec3(vertex_uv.uvs[tile], 1.0)).xy;
        vec2 sample_uv = uv + hash(sample_id);
        vec2 sample_value = texture(u_exemplar_texture, sample_uv).rg;
        displacement += weight * sample_value;
        weight_sum += weight;
    }

    if (weight_sum > 0.000001) {
        displacement /= weight_sum;
    }
    return displacement * transform_data.intensity;
}

vec3 oceanPatchDisplacement(
    VertexUV vertex_uv,
    vec3 tangent,
    vec3 bitangent,
    vec3 normal,
    float time
) {
    vec3 displacement = vec3(0.0);

    for (int i = 0; i < WAVE_TRAINS_COUNT; ++i) {
        wave_train_query query = wave_train_query(
            u_wave_wavelengths[i],
            u_wave_orientations[i],
            u_wave_profiles[i]
        );
        if (query.profile <= 0.0) continue;

        control_fields fields = sample_control_fields(query);
        TB_transform_data transform_data = TB_transform_data(
            fields.profile,
            waveTransform(fields, time)
        );
        vec2 G = TB_tiling_and_blending(vertex_uv, transform_data);
        float magnitude = length(G);
        if (magnitude > 0.000001) {
            G = normalize(G) * tanh(magnitude);
        }
        G *= query.wavelength / (2.0 * OCEAN_PI);
        vec3 local_displacement = vec3(
            -cos(query.orientation) * G.x,
            sin(query.orientation) * G.x,
            -G.y
        );
        displacement += tangent * local_displacement.x
            + bitangent * local_displacement.y
            + normal * local_displacement.z;
    }
    return displacement;
}
