@group(0) @binding(0) var fine: texture_3d<f32>;
@group(0) @binding(1) var coarse_rhs: texture_storage_3d<r32float, write>;

// Pass C. Average each 2x2x2 block into one coarse cell.
// The fine residual uses the h=1 stencil. On the coarse grid the same stencil
// spans 2h, so the operator is 4x stronger. 4 * (sum / 8) = sum / 2.
@compute @workgroup_size(8, 8, 4)
fn coarsen(@builtin(global_invocation_id) id: vec3<u32>) {
  let coarse_size = textureDimensions(coarse_rhs);
  if (any(id >= coarse_size)) {
    return;
  }

  let i = vec3<i32>(id) * 2;
  let sum = textureLoad(fine, i, 0).x
    + textureLoad(fine, i + vec3(1, 0, 0), 0).x
    + textureLoad(fine, i + vec3(0, 1, 0), 0).x
    + textureLoad(fine, i + vec3(1, 1, 0), 0).x
    + textureLoad(fine, i + vec3(0, 0, 1), 0).x
    + textureLoad(fine, i + vec3(1, 0, 1), 0).x
    + textureLoad(fine, i + vec3(0, 1, 1), 0).x
    + textureLoad(fine, i + vec3(1, 1, 1), 0).x;
  textureStore(coarse_rhs, vec3<i32>(id), vec4(sum * 0.5));
}
