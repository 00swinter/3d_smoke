@group(0) @binding(0) var scalar_field: texture_storage_3d<r32float, write>;

@compute @workgroup_size(8, 8, 4)
fn clear_scalar(@builtin(global_invocation_id) id: vec3<u32>) {
  if (any(id >= textureDimensions(scalar_field))) {
    return;
  }
  textureStore(scalar_field, vec3<i32>(id), vec4(0.0));
}

@group(0) @binding(0) var vector_field: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 4)
fn clear_vector(@builtin(global_invocation_id) id: vec3<u32>) {
  if (any(id >= textureDimensions(vector_field))) {
    return;
  }
  textureStore(vector_field, vec3<i32>(id), vec4(0.0));
}
