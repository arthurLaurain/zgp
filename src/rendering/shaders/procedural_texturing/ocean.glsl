const int WAVE_TRAINS_COUNT = 5;
const float OCEAN_PI = 3.14159265358979323846;
const float OCEAN_GRAVITY = 9.81;
const float EXEMPLAR_FREQUENCY = 10.0;

uniform sampler2D u_exemplar_texture;
uniform float u_ocean_time;
uniform float u_wave_wavelengths[WAVE_TRAINS_COUNT];
uniform float u_wave_orientations[WAVE_TRAINS_COUNT];
uniform float u_wave_profiles[WAVE_TRAINS_COUNT];
uniform samplerBuffer u_rotation_tile;
uniform samplerBuffer u_dir_ref_tile;
uniform samplerBuffer u_normal_samples;

struct VertexUV {
    uint samples[3];
    vec2 uvs[3];
    float distance_to_boundary[3];
};

struct FP
{
    vec2 uv;
    vec2 dx;
    vec2 dy;
};

struct VertexFP
{
    uint samples[3];
    FP fp[3];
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

FP make_fp(vec2 uv, vec2 dx, vec2 dy)
{
    FP fp;
    fp.uv = uv;
    fp.dx = dx;
    fp.dy = dy;
    return fp;
}

mat3 translate(vec2 offset) {
    return mat3(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        offset.x, offset.y, 1.0
    );
}

mat2 rotate2D(float theta)
{
  return mat2(cos(theta), sin(theta), -sin(theta), cos(theta));
}

mat3 rotate3D(float angle) {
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

vec2 transform_point(vec2 A, mat3 T) {
    return (T * vec3(A, 1)).xy;
}

vec2 transform_direction(vec2 A, mat3 T) {
    return (T * vec3(A, 0)).xy;
}

FP footprint_transform_fp(FP P, mat3 T) {
    FP ans;

    ans.uv = transform_point(P.uv, T);
    ans.dx = transform_direction(P.dx, T);
    ans.dy = transform_direction(P.dy, T);

    return ans;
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
        * rotate3D(fields.orientation)
        * scale(vec2(fields.frequency))
        * scale(vec2(1.0 / EXEMPLAR_FREQUENCY));
}

vec2 TB_tiling_and_blending(
    VertexFP vertexFP,
    TB_transform_data transform_data
) {
    vec2 displacement = vec2(0.0);
    float weight_sum = 0.0;

    for (int tile = 0; tile < 3; ++tile) {
        uint sample_id = vertexFP.samples[tile];
        if (sample_id == 0xffffffffu) continue;

        float weight = max(vertexFP.distance_to_boundary[tile], 0.0);
        FP fp = footprint_transform_fp(vertexFP.fp[tile], transform_data.transform);

        fp.uv = fp.uv + hash(sample_id);
        vec2 sample_value = textureGrad(u_exemplar_texture, fp.uv, fp.dx, fp.dy).rg;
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
    VertexFP vertexFP;
    vertexFP.samples = vertex_uv.samples;
    vertexFP.distance_to_boundary = vertex_uv.distance_to_boundary;
    vertexFP.fp[0] = make_fp(vertex_uv.uvs[0], vec2(1,0), vec2(0,1));
    vertexFP.fp[1] = make_fp(vertex_uv.uvs[1], vec2(1,0), vec2(0,1));
    vertexFP.fp[2] = make_fp(vertex_uv.uvs[2], vec2(1,0), vec2(0,1));

    vec3 edge_ref_tile[3];
    edge_ref_tile[0] = texelFetch(u_dir_ref_tile, int(vertexFP.samples[0])).rgb;
    edge_ref_tile[1] = texelFetch(u_dir_ref_tile, int(vertexFP.samples[1])).rgb;
    edge_ref_tile[2] = texelFetch(u_dir_ref_tile, int(vertexFP.samples[2])).rgb;

    float w[3];
    float sum_distance = vertexFP.distance_to_boundary[0] + vertexFP.distance_to_boundary[1] + vertexFP.distance_to_boundary[2];
    w[0] = vertexFP.distance_to_boundary[0] / sum_distance;
    w[1] = vertexFP.distance_to_boundary[1] / sum_distance;
    w[2] = vertexFP.distance_to_boundary[2] / sum_distance;

    vec3 rotation_per_sample[3];
    rotation_per_sample[0] = texelFetch(u_rotation_tile, int(vertexFP.samples[0])).rgb;
    rotation_per_sample[1] = texelFetch(u_rotation_tile, int(vertexFP.samples[1])).rgb;
    rotation_per_sample[2] = texelFetch(u_rotation_tile, int(vertexFP.samples[2])).rgb;
    vec3 interpolated_rotation = w[0] * rotation_per_sample[0] + w[1] * rotation_per_sample[1] + w[2] * rotation_per_sample[2];
    
    float angle_per_sample[3];
    angle_per_sample[0] = 0;
    angle_per_sample[1] = 0;
    angle_per_sample[2] = 0;

    vec3 normal_per_sample[3];
    normal_per_sample[0] = texelFetch(u_normal_samples, int(vertexFP.samples[0])).rgb;
    normal_per_sample[1] = texelFetch(u_normal_samples, int(vertexFP.samples[1])).rgb;
    normal_per_sample[2] = texelFetch(u_normal_samples, int(vertexFP.samples[2])).rgb;
    for (int i = 0; i < 3; i++)
    {
        if (length(interpolated_rotation) > 0.)
        {
            vec3 normal = normalize(normal_per_sample[i]);
            angle_per_sample[i] = atan(dot(normal, cross(edge_ref_tile[i], interpolated_rotation)), dot(edge_ref_tile[i], interpolated_rotation));
        }
        mat2 rotation_transform = inverse(rotate2D(angle_per_sample[i]));
        vertexFP.fp[i].uv = rotation_transform * vertexFP.fp[i].uv;
        vertexFP.fp[i].dx = rotation_transform * vertexFP.fp[i].dx;
        vertexFP.fp[i].dy = rotation_transform * vertexFP.fp[i].dy;
    }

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
        vec2 G = TB_tiling_and_blending(vertexFP, transform_data);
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
