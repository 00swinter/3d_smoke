@group(0) @binding(0) var fine_in: texture_3d<f32>;
@group(0) @binding(1) var coarse_in: texture_3d<f32>;
@group(0) @binding(2) var fine_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var coarse_sampler: sampler;

fn sample_tex(tex: texture_3d<f32>, samp: sampler, pos: vec3<f32>) -> f32 {
  let size = vec3<f32>(textureDimensions(tex));
  let p = clamp(pos, vec3<f32>(0.0), size - 1.0);
  return textureSampleLevel(tex, samp, (p + 0.5) / size, 0.0).x;
}

fn is_open(coord: vec3<i32>, size: vec3<i32>) -> bool {
  return coord.x == 0 || coord.z == 0 || coord.x + 1 == size.x || coord.y + 1 == size.y || coord.z + 1 == size.z;
}

// Pass C. Add the coarse correction onto the fine pressure.
// Restriction averaged the 2x2x2 block centered at 2*id+0.5, so sample that center.
// Open faces stay at Dirichlet p = 0; the correction must not lift them.
@compute @workgroup_size(8, 8, 4)
fn prolongate(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(fine_in);
  if (any(id >= size)) {
    return;
  }

  let coord = vec3<i32>(id);
  if (is_open(coord, vec3<i32>(size))) {
    textureStore(fine_out, coord, vec4(0.0));
    return;
  }
  let coarse_pos = (vec3<f32>(id) + 0.5) * 0.5 - 0.5;
  let corrected = textureLoad(fine_in, coord, 0).x + sample_tex(coarse_in, coarse_sampler, coarse_pos);
  textureStore(fine_out, coord, vec4(corrected));
}
