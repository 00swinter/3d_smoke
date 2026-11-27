@group(0) @binding(0) var fine_in: texture_3d<f32>;
@group(0) @binding(1) var coarse_in: texture_3d<f32>;
@group(0) @binding(2) var fine_out: texture_storage_3d<r32float, write>;

fn sample_tex(tex: texture_3d<f32>, pos: vec3<f32>) -> f32 {
  let max_i = vec3<i32>(textureDimensions(tex)) - 1;
  let p = clamp(pos, vec3<f32>(0.0), vec3<f32>(max_i));
  let i0 = vec3<i32>(floor(p));
  let f = fract(p);
  let i1 = min(i0 + 1, max_i);

  let c000 = textureLoad(tex, i0, 0).x;
  let c100 = textureLoad(tex, vec3(i1.x, i0.y, i0.z), 0).x;
  let c010 = textureLoad(tex, vec3(i0.x, i1.y, i0.z), 0).x;
  let c110 = textureLoad(tex, vec3(i1.x, i1.y, i0.z), 0).x;
  let c001 = textureLoad(tex, vec3(i0.x, i0.y, i1.z), 0).x;
  let c101 = textureLoad(tex, vec3(i1.x, i0.y, i1.z), 0).x;
  let c011 = textureLoad(tex, vec3(i0.x, i1.y, i1.z), 0).x;
  let c111 = textureLoad(tex, i1, 0).x;

  let y0 = mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y);
  let y1 = mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y);
  return mix(y0, y1, f.z);
}

fn is_open(coord: vec3<i32>, size: vec3<i32>) -> bool {
  return coord.x == 0 || coord.z == 0 || coord.x + 1 == size.x || coord.y + 1 == size.y || coord.z + 1 == size.z;
}

// Pass C. Add the coarse correction onto the fine pressure.
// Restriction averaged the 2x2x2 block centered at 2*id+0.5, so sample that center.
// Open faces stay at Dirichlet p = 0; the correction must not lift them.
@compute @workgroup_size(4, 4, 4)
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
  let corrected = textureLoad(fine_in, coord, 0).x + sample_tex(coarse_in, coarse_pos);
  textureStore(fine_out, coord, vec4(corrected));
}
