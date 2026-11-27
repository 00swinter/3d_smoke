const DT = 0.5;

@group(0) @binding(0) var density_read: texture_3d<f32>;
@group(0) @binding(1) var velocity_read: texture_3d<f32>;
@group(0) @binding(2) var pressure_read: texture_3d<f32>;
@group(0) @binding(3) var density_write: texture_storage_3d<r32float, write>;
@group(0) @binding(4) var velocity_write: texture_storage_3d<rgba32float, write>;
@group(0) @binding(5) var pressure_write: texture_storage_3d<r32float, write>;

fn sample_tex(tex: texture_3d<f32>, pos: vec3<f32>) -> vec4<f32> {
  let max_i = vec3<i32>(textureDimensions(tex)) - 1;
  let p = clamp(pos, vec3<f32>(0.0), vec3<f32>(max_i));
  let i0 = vec3<i32>(floor(p));
  let f = fract(p);
  let i1 = min(i0 + 1, max_i);

  let c000 = textureLoad(tex, i0, 0);
  let c100 = textureLoad(tex, vec3(i1.x, i0.y, i0.z), 0);
  let c010 = textureLoad(tex, vec3(i0.x, i1.y, i0.z), 0);
  let c110 = textureLoad(tex, vec3(i1.x, i1.y, i0.z), 0);
  let c001 = textureLoad(tex, vec3(i0.x, i0.y, i1.z), 0);
  let c101 = textureLoad(tex, vec3(i1.x, i0.y, i1.z), 0);
  let c011 = textureLoad(tex, vec3(i0.x, i1.y, i1.z), 0);
  let c111 = textureLoad(tex, i1, 0);

  let y0 = mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y);
  let y1 = mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y);
  return mix(y0, y1, f.z);
}

// Pass B. value(pos) = value(pos - dt * vel).
@compute @workgroup_size(4, 4, 4)
fn advect(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(density_read);
  if (any(id >= size)) {
    return;
  }

  let pos = vec3<f32>(id);
  let vel = sample_tex(velocity_read, pos).xyz;
  let src = pos - DT * vel;
  let coord = vec3<i32>(id);

  textureStore(density_write, coord, vec4(sample_tex(density_read, src).x));
  textureStore(velocity_write, coord, sample_tex(velocity_read, src));
  textureStore(pressure_write, coord, vec4(sample_tex(pressure_read, src).x));
}
