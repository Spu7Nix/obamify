struct Params {
    node_count: u32,
    edge_count: u32,
    epsilon: f32,
    edge_group_width: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> costs: array<f32>;
@group(0) @binding(2) var<storage, read> columns: array<u32>;
@group(0) @binding(3) var<storage, read> row_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> column_offsets: array<u32>;
@group(0) @binding(5) var<storage, read> column_edges: array<u32>;
@group(0) @binding(6) var<storage, read_write> row_scale: array<f32>;
@group(0) @binding(7) var<storage, read_write> column_scale: array<f32>;
@group(0) @binding(8) var<storage, read_write> probabilities: array<f32>;

@compute @workgroup_size(64)
fn initialize(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index < params.node_count {
        row_scale[index] = 0.0;
        column_scale[index] = 0.0;
    }
}

@compute @workgroup_size(64)
fn normalize_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.x;
    if row >= params.node_count { return; }
    let start = row_offsets[row];
    let end = row_offsets[row + 1u];
    var maximum = -3.402823e+38;
    for (var edge = start; edge < end; edge += 1u) {
        let col = columns[edge];
        maximum = max(maximum, column_scale[col] - costs[edge] / params.epsilon);
    }
    var sum = 0.0;
    for (var edge = start; edge < end; edge += 1u) {
        let col = columns[edge];
        sum += exp(column_scale[col] - costs[edge] / params.epsilon - maximum);
    }
    row_scale[row] = -maximum - log(max(sum, 1.0e-30));
}

@compute @workgroup_size(64)
fn normalize_columns(@builtin(global_invocation_id) id: vec3<u32>) {
    let col = id.x;
    if col >= params.node_count { return; }
    let start = column_offsets[col];
    let end = column_offsets[col + 1u];
    var maximum = -3.402823e+38;
    for (var slot = start; slot < end; slot += 1u) {
        let edge = column_edges[slot];
        // Candidate edges are stored in fixed-size 50-edge row blocks.
        let row = edge / (params.edge_count / params.node_count);
        maximum = max(maximum, row_scale[row] - costs[edge] / params.epsilon);
    }
    var sum = 0.0;
    for (var slot = start; slot < end; slot += 1u) {
        let edge = column_edges[slot];
        let row = edge / (params.edge_count / params.node_count);
        sum += exp(row_scale[row] - costs[edge] / params.epsilon - maximum);
    }
    column_scale[col] = -maximum - log(max(sum, 1.0e-30));
}

@compute @workgroup_size(64)
fn write_probabilities(@builtin(global_invocation_id) id: vec3<u32>) {
    let edge = id.x + id.y * params.edge_group_width * 64u;
    if edge < params.edge_count {
        let col = columns[edge];
        let row = edge / (params.edge_count / params.node_count);
        probabilities[edge] = exp(row_scale[row] + column_scale[col] - costs[edge] / params.epsilon);
    }
}
