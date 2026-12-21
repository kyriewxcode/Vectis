// Packed meshes only. See city/traversal.rs. Each lane owns a disjoint
// downward path. A replacement with N children and M (<= N) members inherits
// M lanes and forks N-M extra paths. The first matching node ends each walk.
// Directory = [word offset, root lanes, all lanes, local bounding radius].
// Per mesh: uint2 lanes[] = [cluster, parent error], then uint child[clusters].

uint traversalWork(Instance inst, uint key, uint2 limit) {
    ByteAddressBuffer paths = ResourceDescriptorHeap[packedAux.x];
    uint4 tree = paths.Load4(key * 16u);
    // Streaming may already have cut almost the entire tree. For a narrow
    // prefix a linear scan is cheaper than pointer chasing and reductions.
    if (tree.x == 0u || tree.y * 2u > limit.x) return 0u;

    // Extra paths start in descending order of the error that activates
    // them. Exclude whole suffixes without scanning any of their nodes.
    // A page boundary through a group must drop ALL forks at its error.
    float threshold = asfloat(limit.y);
    if (clusterLodError > 0.0) {
        float3 scales = abs(inst.scale);
        float scale = max(scales.x, max(scales.y, scales.z));
        float nearest = 1.0;
        if (lodConfig.w == 1.0) {
            float3 origin = origins[inst.chunk].xyz;
            float span = asfloat(tree.w) * scale;
            // Round toward finer work. Near or ambiguous cases always run
            // the same per-node lodFits test as the original path.
            float guard = 1e-4 * (1.0 + span + dot(abs(origin) + abs(inst.position), float3(1,1,1)));
            nearest = dot(planes[4].xyz, origin + inst.position) - span - guard;
        }
        if (nearest > lodConfig.z && scale > 0.0) {
            float cutoff = clusterLodError * nearest / (0.5001 * lodConfig.x * scale);
            threshold = max(threshold, cutoff);
        }
    }
    uint lo = tree.y, hi = tree.z;
    if (threshold <= 0.0) return hi;
    [loop] while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        float error = asfloat(paths.Load(4u * (tree.x + 2u * mid + 1u)));
        if (error > threshold) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

bool walkCluster(Instance inst, uint key, uint nodes, uint count, float floorError,
                 uint path, out uint cluster, out uint visited) {
    ByteAddressBuffer paths = ResourceDescriptorHeap[packedAux.x];
    uint3 tree = paths.Load3(key * 16u);
    cluster = paths.Load(4u * (tree.x + 2u * path));
    visited = 0u;
    if (cluster >= count) return false;
    if (path >= tree.y) {
        // Side branches have a shared parent switch. Nested spheres and
        // monotone errors imply that a failing parent has no fitting ancestor.
        uint parent = pageTable[nodes + 7u * cluster + 5u];
        if (lodFits(inst, nodes + 7u * parent, floorError)) return false;
    }
    uint links = tree.x + 2u * tree.z;
    [loop] while (cluster < count) {
        ++visited;
        if (lodFits(inst, nodes + 7u * cluster, floorError)) return true;
        cluster = paths.Load(4u * (links + cluster));
    }
    return false;
}
