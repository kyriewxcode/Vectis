#include "vectis_jolt_bridge.h"

// Always include Jolt.h before any other Jolt header.
#include <Jolt/Jolt.h>

JPH_SUPPRESS_WARNING_PUSH
JPH_SUPPRESS_WARNINGS

#include <Jolt/ConfigurationString.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/AllowedDOFs.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyFilter.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Character/CharacterVirtual.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/SwingTwistConstraint.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Vehicle/VehicleCollisionTester.h>
#include <Jolt/Physics/Vehicle/VehicleConstraint.h>
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>
#include <Jolt/RegisterTypes.h>

JPH_SUPPRESS_WARNING_POP

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace JPH;

constexpr ObjectLayer kLayerStatic = static_cast<ObjectLayer>(VECTIS_LAYER_STATIC);
constexpr ObjectLayer kLayerDynamic = static_cast<ObjectLayer>(VECTIS_LAYER_DYNAMIC);
constexpr ObjectLayer kLayerVehicle = static_cast<ObjectLayer>(VECTIS_LAYER_VEHICLE);
constexpr ObjectLayer kLayerCharacter = static_cast<ObjectLayer>(VECTIS_LAYER_CHARACTER);
constexpr ObjectLayer kLayerRagdoll = static_cast<ObjectLayer>(VECTIS_LAYER_RAGDOLL);
constexpr ObjectLayer kLayerNoCollide = static_cast<ObjectLayer>(VECTIS_LAYER_NO_COLLIDE);
constexpr uint kNumObjectLayers = 6;

namespace BroadPhaseLayers {
constexpr BroadPhaseLayer kNonMoving(0);
constexpr BroadPhaseLayer kMoving(1);
constexpr uint kNumLayers = 2;
} // namespace BroadPhaseLayers

void write_error(char *buf, size_t buf_len, const char *msg) {
    if (buf == nullptr || buf_len == 0) {
        return;
    }
    if (msg == nullptr) {
        buf[0] = '\0';
        return;
    }
    const size_t len = std::strlen(msg);
    const size_t copy_len = (len < buf_len - 1) ? len : (buf_len - 1);
    std::memcpy(buf, msg, copy_len);
    buf[copy_len] = '\0';
}

void silent_trace(const char * /*fmt*/, ...) {}

void ensure_jolt_initialized() {
    static std::once_flag s_init_once;
    std::call_once(s_init_once, []() {
        RegisterDefaultAllocator();
        Trace = silent_trace;
        Factory::sInstance = new Factory();
        RegisterTypes();
    });
}

inline RVec3 to_rvec3(const double v[3]) {
    return RVec3(static_cast<Real>(v[0]), static_cast<Real>(v[1]), static_cast<Real>(v[2]));
}

inline void from_rvec3(RVec3Arg v, double out[3]) {
    out[0] = static_cast<double>(v.GetX());
    out[1] = static_cast<double>(v.GetY());
    out[2] = static_cast<double>(v.GetZ());
}

inline Vec3 to_vec3(const double v[3]) {
    return Vec3(static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]));
}

inline void from_vec3(Vec3Arg v, double out[3]) {
    out[0] = static_cast<double>(v.GetX());
    out[1] = static_cast<double>(v.GetY());
    out[2] = static_cast<double>(v.GetZ());
}

inline Quat to_quat(const double q[4]) {
    const double len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (len_sq <= 0.0 || !std::isfinite(len_sq)) {
        return Quat::sIdentity();
    }
    const double inv = 1.0 / std::sqrt(len_sq);
    return Quat(
        static_cast<float>(q[0] * inv),
        static_cast<float>(q[1] * inv),
        static_cast<float>(q[2] * inv),
        static_cast<float>(q[3] * inv)
    ).Normalized();
}

inline void from_quat(QuatArg q, double out[4]) {
    out[0] = static_cast<double>(q.GetX());
    out[1] = static_cast<double>(q.GetY());
    out[2] = static_cast<double>(q.GetZ());
    out[3] = static_cast<double>(q.GetW());
}

inline bool is_valid_layer(uint32_t layer) {
    return layer < kNumObjectLayers;
}

class VectisBPLayerInterface final : public BroadPhaseLayerInterface {
public:
    VectisBPLayerInterface() {
        m_map[kLayerStatic] = BroadPhaseLayers::kNonMoving;
        m_map[kLayerDynamic] = BroadPhaseLayers::kMoving;
        m_map[kLayerVehicle] = BroadPhaseLayers::kMoving;
        m_map[kLayerCharacter] = BroadPhaseLayers::kMoving;
        m_map[kLayerRagdoll] = BroadPhaseLayers::kMoving;
        m_map[kLayerNoCollide] = BroadPhaseLayers::kMoving;
    }

    uint GetNumBroadPhaseLayers() const override {
        return BroadPhaseLayers::kNumLayers;
    }

    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer inLayer) const override {
        if (inLayer >= kNumObjectLayers) {
            return BroadPhaseLayers::kMoving;
        }
        return m_map[inLayer];
    }

#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char *GetBroadPhaseLayerName(BroadPhaseLayer inLayer) const override {
        switch (static_cast<BroadPhaseLayer::Type>(inLayer)) {
            case static_cast<BroadPhaseLayer::Type>(BroadPhaseLayers::kNonMoving):
                return "NON_MOVING";
            case static_cast<BroadPhaseLayer::Type>(BroadPhaseLayers::kMoving):
                return "MOVING";
            default:
                return "INVALID";
        }
    }
#endif

private:
    BroadPhaseLayer m_map[kNumObjectLayers];
};

class VectisObjectVsBPLayerFilter final : public ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(ObjectLayer inLayer1, BroadPhaseLayer inLayer2) const override {
        switch (inLayer1) {
            case kLayerStatic:
                return inLayer2 == BroadPhaseLayers::kMoving;
            case kLayerDynamic:
            case kLayerVehicle:
            case kLayerCharacter:
            case kLayerRagdoll:
                return true;
            case kLayerNoCollide:
            default:
                return false;
        }
    }
};

class VectisObjectLayerPairFilter final : public ObjectLayerPairFilter {
public:
    bool ShouldCollide(ObjectLayer inObj1, ObjectLayer inObj2) const override {
        if (inObj1 == kLayerNoCollide || inObj2 == kLayerNoCollide) {
            return false;
        }
        if (inObj1 == kLayerStatic) {
            return inObj2 != kLayerStatic;
        }
        if (inObj2 == kLayerStatic) {
            return true;
        }
        // Moving layers (Dynamic, Vehicle, Character, Ragdoll) collide with each other;
        // fine-grained exclusions (ragdoll self-collision, character-in-seat) use GroupFilterTable.
        return true;
    }
};

class RaycastObjectLayerFilter final : public ObjectLayerFilter {
public:
    bool ShouldCollide(ObjectLayer inLayer) const override {
        return inLayer != kLayerNoCollide;
    }
};

struct ContactKey {
    uint32_t body1;
    uint32_t sub1;
    uint32_t body2;
    uint32_t sub2;

    bool operator<(const ContactKey &rhs) const {
        if (body1 != rhs.body1) return body1 < rhs.body1;
        if (sub1 != rhs.sub1) return sub1 < rhs.sub1;
        if (body2 != rhs.body2) return body2 < rhs.body2;
        return sub2 < rhs.sub2;
    }
};

struct ContactRecord {
    uint64_t user_data_1;
    uint64_t user_data_2;
    uint32_t sub_shape_1;
    uint32_t sub_shape_2;
    double world_point_1[3];
    double world_point_2[3];
    double world_normal[3];
    double penetration_depth;
    bool is_sleeping;
    bool updated_this_step;
};

class VectisContactListener final : public ContactListener {
public:
    void OnContactAdded(
        const Body &inBody1,
        const Body &inBody2,
        const ContactManifold &inManifold,
        ContactSettings & /*ioSettings*/
    ) override {
        record_manifold(inBody1, inBody2, inManifold);
    }

    void OnContactPersisted(
        const Body &inBody1,
        const Body &inBody2,
        const ContactManifold &inManifold,
        ContactSettings & /*ioSettings*/
    ) override {
        record_manifold(inBody1, inBody2, inManifold);
    }

    void OnContactRemoved(const SubShapeIDPair &inSubShapePair) override {
        const ContactKey key{
            inSubShapePair.GetBody1ID().GetIndexAndSequenceNumber(),
            inSubShapePair.GetSubShapeID1().GetValue(),
            inSubShapePair.GetBody2ID().GetIndexAndSequenceNumber(),
            inSubShapePair.GetSubShapeID2().GetValue()
        };
        std::lock_guard<std::mutex> lock(m_mutex);
        m_pending_removed.push_back(key);
    }

    void ReconcileAfterStep(const PhysicsSystem &physics) {
        std::lock_guard<std::mutex> lock(m_mutex);
        const BodyLockInterfaceNoLock &lock_iface = physics.GetBodyLockInterfaceNoLock();

        // Prune sleeping contacts if either body was removed or woke up without re-contacting.
        for (auto it = m_contacts.begin(); it != m_contacts.end(); ) {
            if (it->second.is_sleeping && !it->second.updated_this_step) {
                const Body *b1 = lock_iface.TryGetBody(BodyID(it->first.body1));
                const Body *b2 = lock_iface.TryGetBody(BodyID(it->first.body2));
                if (b1 == nullptr || b2 == nullptr || b1->IsActive() || b2->IsActive()) {
                    it = m_contacts.erase(it);
                    continue;
                }
            }
            ++it;
        }

        // Process OnContactRemoved events: preserve resting contacts when bodies go to sleep,
        // remove contacts when active bodies genuinely separate or a body was destroyed.
        for (const ContactKey &key : m_pending_removed) {
            auto it = m_contacts.find(key);
            if (it == m_contacts.end() || it->second.updated_this_step) {
                continue;
            }
            const Body *b1 = lock_iface.TryGetBody(BodyID(key.body1));
            const Body *b2 = lock_iface.TryGetBody(BodyID(key.body2));
            if (b1 == nullptr || b2 == nullptr) {
                m_contacts.erase(it);
            } else if (!b1->IsActive() && !b2->IsActive()) {
                it->second.is_sleeping = true;
            } else {
                m_contacts.erase(it);
            }
        }
        m_pending_removed.clear();

        for (auto &kv : m_contacts) {
            kv.second.updated_this_step = false;
        }
    }

    void PurgeBody(uint32_t jolt_body_id) {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (auto it = m_contacts.begin(); it != m_contacts.end(); ) {
            if (it->first.body1 == jolt_body_id || it->first.body2 == jolt_body_id) {
                it = m_contacts.erase(it);
            } else {
                ++it;
            }
        }
    }

    void ShiftContacts(const double delta[3]) {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (auto &kv : m_contacts) {
            for (int i = 0; i < 3; ++i) {
                kv.second.world_point_1[i] += delta[i];
                kv.second.world_point_2[i] += delta[i];
            }
        }
    }

    uint32_t Count() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return static_cast<uint32_t>(m_contacts.size());
    }

    std::vector<VectisContactPairC> ExportCanonicalSorted() const {
        std::vector<VectisContactPairC> out;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            out.reserve(m_contacts.size());
            for (const auto &kv : m_contacts) {
                const ContactRecord &rec = kv.second;
                VectisContactPairC item{};
                const bool swap_order =
                    (rec.user_data_1 > rec.user_data_2) ||
                    (rec.user_data_1 == rec.user_data_2 && rec.sub_shape_1 > rec.sub_shape_2);
                if (!swap_order) {
                    item.user_data_a = rec.user_data_1;
                    item.user_data_b = rec.user_data_2;
                    item.sub_shape_a = rec.sub_shape_1;
                    item.sub_shape_b = rec.sub_shape_2;
                    for (int i = 0; i < 3; ++i) {
                        item.world_point_a[i] = rec.world_point_1[i];
                        item.world_point_b[i] = rec.world_point_2[i];
                        item.world_normal[i] = rec.world_normal[i];
                    }
                } else {
                    item.user_data_a = rec.user_data_2;
                    item.user_data_b = rec.user_data_1;
                    item.sub_shape_a = rec.sub_shape_2;
                    item.sub_shape_b = rec.sub_shape_1;
                    for (int i = 0; i < 3; ++i) {
                        item.world_point_a[i] = rec.world_point_2[i];
                        item.world_point_b[i] = rec.world_point_1[i];
                        item.world_normal[i] = -rec.world_normal[i];
                    }
                }
                item.penetration_depth = rec.penetration_depth;
                item.is_sleeping = rec.is_sleeping ? 1u : 0u;
                out.push_back(item);
            }
        }
        std::sort(out.begin(), out.end(), [](const VectisContactPairC &a, const VectisContactPairC &b) {
            if (a.user_data_a != b.user_data_a) return a.user_data_a < b.user_data_a;
            if (a.user_data_b != b.user_data_b) return a.user_data_b < b.user_data_b;
            if (a.sub_shape_a != b.sub_shape_a) return a.sub_shape_a < b.sub_shape_a;
            return a.sub_shape_b < b.sub_shape_b;
        });
        return out;
    }

private:
    void record_manifold(
        const Body &inBody1,
        const Body &inBody2,
        const ContactManifold &inManifold
    ) {
        const ContactKey key{
            inBody1.GetID().GetIndexAndSequenceNumber(),
            inManifold.mSubShapeID1.GetValue(),
            inBody2.GetID().GetIndexAndSequenceNumber(),
            inManifold.mSubShapeID2.GetValue()
        };

        // Ignore strictly speculative contacts that haven't made physical contact yet.
        if (inManifold.mPenetrationDepth < -1.0e-4f) {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_contacts.erase(key);
            return;
        }

        double p1[3] = {0.0, 0.0, 0.0};
        double p2[3] = {0.0, 0.0, 0.0};
        const uint count1 = static_cast<uint>(inManifold.mRelativeContactPointsOn1.size());
        if (count1 > 0) {
            for (uint i = 0; i < count1; ++i) {
                double pt[3];
                from_rvec3(inManifold.GetWorldSpaceContactPointOn1(i), pt);
                p1[0] += pt[0];
                p1[1] += pt[1];
                p1[2] += pt[2];
            }
            const double inv = 1.0 / static_cast<double>(count1);
            p1[0] *= inv;
            p1[1] *= inv;
            p1[2] *= inv;
        } else {
            from_rvec3(inManifold.mBaseOffset, p1);
        }

        const uint count2 = static_cast<uint>(inManifold.mRelativeContactPointsOn2.size());
        if (count2 > 0) {
            for (uint i = 0; i < count2; ++i) {
                double pt[3];
                from_rvec3(inManifold.GetWorldSpaceContactPointOn2(i), pt);
                p2[0] += pt[0];
                p2[1] += pt[1];
                p2[2] += pt[2];
            }
            const double inv = 1.0 / static_cast<double>(count2);
            p2[0] *= inv;
            p2[1] *= inv;
            p2[2] *= inv;
        } else {
            from_rvec3(inManifold.mBaseOffset, p2);
        }

        ContactRecord rec{};
        rec.user_data_1 = inBody1.GetUserData();
        rec.user_data_2 = inBody2.GetUserData();
        rec.sub_shape_1 = key.sub1;
        rec.sub_shape_2 = key.sub2;
        for (int i = 0; i < 3; ++i) {
            rec.world_point_1[i] = p1[i];
            rec.world_point_2[i] = p2[i];
        }
        from_vec3(inManifold.mWorldSpaceNormal, rec.world_normal);
        rec.penetration_depth = static_cast<double>(inManifold.mPenetrationDepth);
        rec.is_sleeping = false;
        rec.updated_this_step = true;

        std::lock_guard<std::mutex> lock(m_mutex);
        m_contacts[key] = rec;
    }

    mutable std::mutex m_mutex;
    std::map<ContactKey, ContactRecord> m_contacts;
    std::vector<ContactKey> m_pending_removed;
};

ShapeSettings::ShapeResult build_primitive_shape(
    uint32_t kind,
    const double params[3],
    const double *points_xyz,
    uint32_t num_points
) {
    switch (kind) {
        case VECTIS_SHAPE_BOX: {
            const float hx = static_cast<float>(params[0]);
            const float hy = static_cast<float>(params[1]);
            const float hz = static_cast<float>(params[2]);
            const float min_ext = std::min(hx, std::min(hy, hz));
            const float convex_radius = std::min(cDefaultConvexRadius, min_ext * 0.25f);
            BoxShapeSettings settings(Vec3(hx, hy, hz), convex_radius);
            return settings.Create();
        }
        case VECTIS_SHAPE_SPHERE: {
            SphereShapeSettings settings(static_cast<float>(params[0]));
            return settings.Create();
        }
        case VECTIS_SHAPE_CAPSULE: {
            const float half_h = static_cast<float>(params[0]);
            const float radius = static_cast<float>(params[1]);
            CapsuleShapeSettings settings(half_h, radius);
            return settings.Create();
        }
        case VECTIS_SHAPE_CONVEX_HULL: {
            if (points_xyz == nullptr || num_points < 4) {
                ShapeSettings::ShapeResult err;
                err.SetError("convex hull requires at least 4 points");
                return err;
            }
            Array<Vec3> pts;
            pts.reserve(num_points);
            for (uint32_t i = 0; i < num_points; ++i) {
                pts.push_back(Vec3(
                    static_cast<float>(points_xyz[i * 3 + 0]),
                    static_cast<float>(points_xyz[i * 3 + 1]),
                    static_cast<float>(points_xyz[i * 3 + 2])
                ));
            }
            ConvexHullShapeSettings settings(pts, cDefaultConvexRadius);
            return settings.Create();
        }
        default: {
            ShapeSettings::ShapeResult err;
            err.SetError("unsupported primitive shape kind");
            return err;
        }
    }
}

ShapeSettings::ShapeResult build_shape(
    const VectisShapeDescC &desc,
    TempAllocator &temp_alloc
) {
    switch (desc.kind) {
        case VECTIS_SHAPE_BOX:
        case VECTIS_SHAPE_SPHERE:
        case VECTIS_SHAPE_CAPSULE:
        case VECTIS_SHAPE_CONVEX_HULL:
            return build_primitive_shape(desc.kind, desc.params, desc.points_xyz, desc.num_points);

        case VECTIS_SHAPE_TRIANGLE_MESH: {
            if (desc.points_xyz == nullptr || desc.triangle_indices == nullptr ||
                desc.num_points < 3 || desc.num_triangles == 0) {
                ShapeSettings::ShapeResult err;
                err.SetError("triangle mesh requires at least 3 vertices and 1 triangle");
                return err;
            }
            VertexList vertices;
            vertices.reserve(desc.num_points);
            for (uint32_t i = 0; i < desc.num_points; ++i) {
                vertices.push_back(Float3(
                    static_cast<float>(desc.points_xyz[i * 3 + 0]),
                    static_cast<float>(desc.points_xyz[i * 3 + 1]),
                    static_cast<float>(desc.points_xyz[i * 3 + 2])
                ));
            }
            IndexedTriangleList triangles;
            triangles.reserve(desc.num_triangles);
            for (uint32_t t = 0; t < desc.num_triangles; ++t) {
                const uint32_t i0 = desc.triangle_indices[t * 3 + 0];
                const uint32_t i1 = desc.triangle_indices[t * 3 + 1];
                const uint32_t i2 = desc.triangle_indices[t * 3 + 2];
                if (i0 >= desc.num_points || i1 >= desc.num_points || i2 >= desc.num_points) {
                    ShapeSettings::ShapeResult err;
                    err.SetError("triangle mesh index out of bounds");
                    return err;
                }
                triangles.push_back(IndexedTriangle(i0, i1, i2));
            }
            MeshShapeSettings settings(std::move(vertices), std::move(triangles));
            return settings.Create();
        }

        case VECTIS_SHAPE_COMPOUND: {
            if (desc.compound_children == nullptr || desc.num_compound_children == 0) {
                ShapeSettings::ShapeResult err;
                err.SetError("compound shape requires at least 1 child shape");
                return err;
            }
            StaticCompoundShapeSettings compound;
            for (uint32_t i = 0; i < desc.num_compound_children; ++i) {
                const VectisCompoundChildC &child = desc.compound_children[i];
                ShapeSettings::ShapeResult child_res = build_primitive_shape(
                    child.shape_kind,
                    child.params,
                    child.points_xyz,
                    child.num_points
                );
                if (child_res.HasError()) {
                    return child_res;
                }
                compound.AddShape(
                    to_vec3(child.position),
                    to_quat(child.rotation),
                    child_res.Get()
                );
            }
            return compound.Create(temp_alloc);
        }

        default: {
            ShapeSettings::ShapeResult err;
            err.SetError("unknown shape kind");
            return err;
        }
    }
}

EMotionType to_motion_type(uint32_t m) {
    switch (m) {
        case VECTIS_MOTION_STATIC: return EMotionType::Static;
        case VECTIS_MOTION_KINEMATIC: return EMotionType::Kinematic;
        case VECTIS_MOTION_DYNAMIC: return EMotionType::Dynamic;
        default: return EMotionType::Static;
    }
}

uint32_t from_motion_type(EMotionType m) {
    switch (m) {
        case EMotionType::Static: return VECTIS_MOTION_STATIC;
        case EMotionType::Kinematic: return VECTIS_MOTION_KINEMATIC;
        case EMotionType::Dynamic: return VECTIS_MOTION_DYNAMIC;
        default: return VECTIS_MOTION_STATIC;
    }
}

struct ConstraintEntry {
    Ref<Constraint> constraint;
    uint32_t body_id_1 = 0;
    uint32_t body_id_2 = 0;
};

struct VehicleEntry {
    uint32_t chassis_body_id = 0;
    Ref<VehicleConstraint> constraint;
    Ref<VehicleCollisionTester> collision_tester;
    float wheel_min_len[4] = {};
    float wheel_max_len[4] = {};
};

struct CharacterEntry {
    Ref<CharacterVirtual> character;
    float step_up_height = 0.35f;
    float stick_to_floor_step_down = 0.5f;
    ObjectLayer layer = kLayerCharacter;
    uint64_t user_data = 0;
};

uint32_t from_ground_state(CharacterBase::EGroundState state) {
    switch (state) {
        case CharacterBase::EGroundState::OnGround: return VECTIS_GROUND_ON_GROUND;
        case CharacterBase::EGroundState::OnSteepGround: return VECTIS_GROUND_ON_STEEP_GROUND;
        case CharacterBase::EGroundState::NotSupported: return VECTIS_GROUND_NOT_SUPPORTED;
        case CharacterBase::EGroundState::InAir:
        default:
            return VECTIS_GROUND_IN_AIR;
    }
}

void fill_character_state(const CharacterEntry &entry, VectisCharacterStateC *out_state) {
    const CharacterVirtual *ch = entry.character.GetPtr();
    from_rvec3(ch->GetPosition(), out_state->position);
    from_quat(ch->GetRotation(), out_state->rotation);
    from_vec3(ch->GetLinearVelocity(), out_state->linear_velocity);
    out_state->ground_state = from_ground_state(ch->GetGroundState());
    out_state->is_supported = ch->IsSupported() ? 1u : 0u;
    const BodyID ground_id = ch->GetGroundBodyID();
    if (!ground_id.IsInvalid()) {
        out_state->has_ground_body = 1u;
        out_state->ground_user_data = ch->GetGroundUserData();
        from_rvec3(ch->GetGroundPosition(), out_state->ground_position);
        from_vec3(ch->GetGroundNormal(), out_state->ground_normal);
    } else {
        out_state->has_ground_body = 0u;
        out_state->ground_user_data = 0;
        for (int i = 0; i < 3; ++i) {
            out_state->ground_position[i] = 0.0;
            out_state->ground_normal[i] = 0.0;
        }
    }
}

} // namespace

struct VectisJoltWorld {
    // Member order matters: destroyed in reverse declaration order.
    std::unique_ptr<TempAllocatorImplWithMallocFallback> temp_allocator;
    std::unique_ptr<JobSystem> job_system;
    VectisBPLayerInterface bp_layer_interface;
    VectisObjectVsBPLayerFilter object_vs_bp_filter;
    VectisObjectLayerPairFilter object_layer_pair_filter;
    VectisContactListener contact_listener;
    std::unordered_map<uint32_t, Ref<GroupFilterTable>> group_filters;
    std::map<uint64_t, ConstraintEntry> constraints;
    std::map<uint32_t, VehicleEntry> vehicles;
    std::map<uint64_t, CharacterEntry> characters;
    std::set<uint32_t> tracked_bodies;
    uint64_t next_constraint_id = 1;
    uint64_t next_character_handle = 1;
    uint32_t next_character_jolt_id = 1;
    uint32_t collision_steps = 1;
    PhysicsSystem physics_system;

    ~VectisJoltWorld() {
        physics_system.SetContactListener(nullptr);

        // Destroy CharacterVirtual instances before PhysicsSystem (each owns its inner rigid body).
        characters.clear();

        // Remove vehicle step listeners and constraints before removing chassis bodies.
        for (auto &kv : vehicles) {
            if (kv.second.constraint != nullptr) {
                physics_system.RemoveStepListener(kv.second.constraint.GetPtr());
                physics_system.RemoveConstraint(kv.second.constraint.GetPtr());
            }
        }
        vehicles.clear();

        for (auto &kv : constraints) {
            if (kv.second.constraint != nullptr) {
                physics_system.RemoveConstraint(kv.second.constraint.GetPtr());
            }
        }
        constraints.clear();

        BodyInterface &bi = physics_system.GetBodyInterfaceNoLock();
        for (uint32_t raw_id : tracked_bodies) {
            const BodyID id(raw_id);
            if (bi.IsAdded(id)) {
                bi.RemoveBody(id);
            }
            bi.DestroyBody(id);
        }
        tracked_bodies.clear();
        group_filters.clear();
    }
};

extern "C" {

const char *vectis_jolt_configuration_string(void) {
    return GetConfigurationString();
}

uint8_t vectis_jolt_is_double_precision(void) {
#ifdef JPH_DOUBLE_PRECISION
    return 1;
#else
    return 0;
#endif
}

uint8_t vectis_jolt_is_cross_platform_deterministic(void) {
#ifdef JPH_CROSS_PLATFORM_DETERMINISTIC
    return 1;
#else
    return 0;
#endif
}

VectisJoltStatus vectis_jolt_world_create(
    const VectisWorldConfigC *config,
    VectisJoltWorld **out_world,
    char *err_buf,
    size_t err_buf_len
) {
    if (config == nullptr || out_world == nullptr) {
        write_error(err_buf, err_buf_len, "null pointer argument");
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    *out_world = nullptr;

    if (config->max_bodies == 0 || config->max_body_pairs == 0 ||
        config->max_contact_constraints == 0 || config->collision_steps == 0 ||
        config->velocity_steps < 2 || config->position_steps == 0) {
        write_error(err_buf, err_buf_len, "invalid world capacity or solver iteration settings");
        return VECTIS_JOLT_ERR_INVALID_PARAM;
    }

    ensure_jolt_initialized();

    auto *world = new (std::nothrow) VectisJoltWorld();
    if (world == nullptr) {
        write_error(err_buf, err_buf_len, "out of memory allocating VectisJoltWorld");
        return VECTIS_JOLT_ERR_INTERNAL;
    }

    const uint32_t temp_bytes = config->temp_allocator_bytes > 0
        ? config->temp_allocator_bytes
        : (10u * 1024u * 1024u);
    world->temp_allocator = std::make_unique<TempAllocatorImplWithMallocFallback>(temp_bytes);

    if (config->worker_threads == 0) {
        world->job_system = std::make_unique<JobSystemSingleThreaded>(cMaxPhysicsJobs);
    } else {
        world->job_system = std::make_unique<JobSystemThreadPool>(
            cMaxPhysicsJobs,
            cMaxPhysicsBarriers,
            static_cast<int>(config->worker_threads)
        );
    }

    world->collision_steps = config->collision_steps;

    world->physics_system.Init(
        config->max_bodies,
        config->num_body_mutexes,
        config->max_body_pairs,
        config->max_contact_constraints,
        world->bp_layer_interface,
        world->object_vs_bp_filter,
        world->object_layer_pair_filter
    );

    PhysicsSettings settings = world->physics_system.GetPhysicsSettings();
    settings.mNumVelocitySteps = config->velocity_steps;
    settings.mNumPositionSteps = config->position_steps;
    settings.mAllowSleeping = (config->allow_sleeping != 0);
    settings.mPenetrationSlop = config->penetration_slop;
    settings.mSpeculativeContactDistance = config->speculative_contact_distance;
    settings.mBaumgarte = config->baumgarte;
    settings.mTimeBeforeSleep = config->time_before_sleep;
    settings.mPointVelocitySleepThreshold = config->point_velocity_sleep_threshold;
    world->physics_system.SetPhysicsSettings(settings);

    world->physics_system.SetGravity(to_vec3(config->gravity));
    world->physics_system.SetContactListener(&world->contact_listener);

    *out_world = world;
    return VECTIS_JOLT_OK;
}

void vectis_jolt_world_destroy(VectisJoltWorld *world) {
    delete world;
}

VectisJoltStatus vectis_jolt_register_group_filter(
    VectisJoltWorld *world,
    uint32_t group_id,
    uint32_t num_sub_groups,
    const uint32_t *disabled_pairs_flat,
    uint32_t num_disabled_pairs,
    char *err_buf,
    size_t err_buf_len
) {
    if (world == nullptr) {
        write_error(err_buf, err_buf_len, "null world pointer");
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (num_sub_groups == 0) {
        write_error(err_buf, err_buf_len, "num_sub_groups must be > 0");
        return VECTIS_JOLT_ERR_INVALID_PARAM;
    }
    if (num_disabled_pairs > 0 && disabled_pairs_flat == nullptr) {
        write_error(err_buf, err_buf_len, "disabled_pairs_flat is null");
        return VECTIS_JOLT_ERR_NULL_ARG;
    }

    Ref<GroupFilterTable> filter = new GroupFilterTable(num_sub_groups);
    for (uint32_t i = 0; i < num_disabled_pairs; ++i) {
        const uint32_t s1 = disabled_pairs_flat[i * 2 + 0];
        const uint32_t s2 = disabled_pairs_flat[i * 2 + 1];
        if (s1 >= num_sub_groups || s2 >= num_sub_groups) {
            write_error(err_buf, err_buf_len, "disabled subgroup index out of range");
            return VECTIS_JOLT_ERR_INVALID_PARAM;
        }
        if (s1 != s2) {
            filter->DisableCollision(s1, s2);
        }
    }
    world->group_filters[group_id] = filter;
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_add_body(
    VectisJoltWorld *world,
    const VectisBodyDescC *desc,
    uint32_t *out_jolt_body_id,
    char *err_buf,
    size_t err_buf_len
) {
    if (world == nullptr || desc == nullptr || out_jolt_body_id == nullptr) {
        write_error(err_buf, err_buf_len, "null argument");
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (!is_valid_layer(desc->collision_layer)) {
        write_error(err_buf, err_buf_len, "invalid collision layer");
        return VECTIS_JOLT_ERR_INVALID_PARAM;
    }

    ShapeSettings::ShapeResult shape_res = build_shape(desc->shape, *world->temp_allocator);
    if (shape_res.HasError()) {
        write_error(err_buf, err_buf_len, shape_res.GetError().c_str());
        return VECTIS_JOLT_ERR_SHAPE_CREATE;
    }

    const EMotionType motion_type = to_motion_type(desc->motion_type);
    const ObjectLayer layer = static_cast<ObjectLayer>(desc->collision_layer);

    BodyCreationSettings bcs(
        shape_res.Get(),
        to_rvec3(desc->position),
        to_quat(desc->rotation),
        motion_type,
        layer
    );
    bcs.mUserData = desc->user_data;
    bcs.mRestitution = static_cast<float>(desc->restitution);
    bcs.mFriction = static_cast<float>(desc->friction);
    bcs.mLinearDamping = static_cast<float>(desc->linear_damping);
    bcs.mAngularDamping = static_cast<float>(desc->angular_damping);
    bcs.mGravityFactor = static_cast<float>(desc->gravity_factor);
    bcs.mAllowSleeping = (desc->allow_sleeping != 0);
    bcs.mIsSensor = (desc->is_sensor != 0);
    bcs.mMotionQuality = (desc->motion_quality == VECTIS_QUALITY_LINEAR_CAST)
        ? EMotionQuality::LinearCast
        : EMotionQuality::Discrete;
    bcs.mLinearVelocity = to_vec3(desc->linear_velocity);
    bcs.mAngularVelocity = to_vec3(desc->angular_velocity);

    if (motion_type != EMotionType::Static) {
        const EAllowedDOFs dofs = static_cast<EAllowedDOFs>(desc->allowed_dofs);
        if (dofs == EAllowedDOFs::None) {
            write_error(err_buf, err_buf_len, "allowed_dofs cannot be None for non-static body");
            return VECTIS_JOLT_ERR_INVALID_PARAM;
        }
        bcs.mAllowedDOFs = dofs;
    }

    if (motion_type == EMotionType::Dynamic && desc->has_mass_override != 0) {
        bcs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
        bcs.mMassPropertiesOverride.mMass = static_cast<float>(desc->mass_kg);
    }

    if (desc->has_collision_group != 0) {
        auto it = world->group_filters.find(desc->collision_group_id);
        if (it == world->group_filters.end()) {
            write_error(err_buf, err_buf_len, "collision_group_id has no registered GroupFilterTable");
            return VECTIS_JOLT_ERR_INVALID_PARAM;
        }
        bcs.mCollisionGroup = CollisionGroup(
            it->second,
            desc->collision_group_id,
            desc->collision_sub_group_id
        );
    }

    BodyInterface &bi = world->physics_system.GetBodyInterface();
    const EActivation activation = (motion_type == EMotionType::Static)
        ? EActivation::DontActivate
        : EActivation::Activate;
    const BodyID id = bi.CreateAndAddBody(bcs, activation);
    if (id.IsInvalid()) {
        write_error(err_buf, err_buf_len, "Jolt max_bodies limit reached");
        return VECTIS_JOLT_ERR_BODY_LIMIT;
    }

    const uint32_t raw_id = id.GetIndexAndSequenceNumber();
    world->tracked_bodies.insert(raw_id);
    *out_jolt_body_id = raw_id;
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_remove_body(
    VectisJoltWorld *world,
    uint32_t jolt_body_id
) {
    if (world == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    auto it = world->tracked_bodies.find(jolt_body_id);
    if (it == world->tracked_bodies.end()) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }

    // Defensive cleanup: detach any vehicle constraint or joint referencing this body
    // before removing/destroying it from Jolt.
    auto vit = world->vehicles.find(jolt_body_id);
    if (vit != world->vehicles.end()) {
        if (vit->second.constraint != nullptr) {
            world->physics_system.RemoveStepListener(vit->second.constraint.GetPtr());
            world->physics_system.RemoveConstraint(vit->second.constraint.GetPtr());
        }
        world->vehicles.erase(vit);
    }
    for (auto cit = world->constraints.begin(); cit != world->constraints.end(); ) {
        if (cit->second.body_id_1 == jolt_body_id || cit->second.body_id_2 == jolt_body_id) {
            if (cit->second.constraint != nullptr) {
                world->physics_system.RemoveConstraint(cit->second.constraint.GetPtr());
            }
            cit = world->constraints.erase(cit);
        } else {
            ++cit;
        }
    }

    const BodyID id(jolt_body_id);
    BodyInterface &bi = world->physics_system.GetBodyInterface();
    if (bi.IsAdded(id)) {
        bi.RemoveBody(id);
    }
    bi.DestroyBody(id);
    world->tracked_bodies.erase(it);
    world->contact_listener.PurgeBody(jolt_body_id);
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_optimize_broad_phase(VectisJoltWorld *world) {
    if (world == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    world->physics_system.OptimizeBroadPhase();
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_step(
    VectisJoltWorld *world,
    float dt_seconds,
    VectisStepResultC *out_result
) {
    if (world == nullptr || out_result == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (!std::isfinite(dt_seconds) || dt_seconds <= 0.0f) {
        return VECTIS_JOLT_ERR_INVALID_PARAM;
    }

    const EPhysicsUpdateError err = world->physics_system.Update(
        dt_seconds,
        static_cast<int>(world->collision_steps),
        world->temp_allocator.get(),
        world->job_system.get()
    );

    world->contact_listener.ReconcileAfterStep(world->physics_system);

    out_result->update_error_bits = static_cast<uint32_t>(err);
    out_result->active_body_count = world->physics_system.GetNumActiveBodies(EBodyType::RigidBody);
    out_result->contact_count = world->contact_listener.Count();
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_get_body_state(
    const VectisJoltWorld *world,
    uint32_t jolt_body_id,
    VectisBodyStateC *out_state
) {
    if (world == nullptr || out_state == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (world->tracked_bodies.find(jolt_body_id) == world->tracked_bodies.end()) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }

    const BodyLockRead lock(world->physics_system.GetBodyLockInterface(), BodyID(jolt_body_id));
    if (!lock.Succeeded()) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }

    const Body &body = lock.GetBody();
    out_state->user_data = body.GetUserData();
    out_state->jolt_body_id = jolt_body_id;
    out_state->motion_type = from_motion_type(body.GetMotionType());
    out_state->is_active = body.IsActive() ? 1u : 0u;

    from_rvec3(body.GetPosition(), out_state->position);
    from_quat(body.GetRotation(), out_state->rotation);
    from_vec3(body.GetLinearVelocity(), out_state->linear_velocity);
    from_vec3(body.GetAngularVelocity(), out_state->angular_velocity);

    // Compute world-space AABB in full f64 precision around center-of-mass position
    // so far-from-origin worlds (M14) do not suffer f32 AABB quantization.
    const RVec3 com = body.GetCenterOfMassPosition();
    const AABox rot_bounds = body.GetShape()->GetWorldSpaceBounds(
        Mat44::sRotation(body.GetRotation()),
        Vec3::sOne()
    );
    out_state->aabb_min[0] = static_cast<double>(com.GetX()) + static_cast<double>(rot_bounds.mMin.GetX());
    out_state->aabb_min[1] = static_cast<double>(com.GetY()) + static_cast<double>(rot_bounds.mMin.GetY());
    out_state->aabb_min[2] = static_cast<double>(com.GetZ()) + static_cast<double>(rot_bounds.mMin.GetZ());
    out_state->aabb_max[0] = static_cast<double>(com.GetX()) + static_cast<double>(rot_bounds.mMax.GetX());
    out_state->aabb_max[1] = static_cast<double>(com.GetY()) + static_cast<double>(rot_bounds.mMax.GetY());
    out_state->aabb_max[2] = static_cast<double>(com.GetZ()) + static_cast<double>(rot_bounds.mMax.GetZ());

    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_set_body_transform(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    const double position[3],
    const double rotation[4],
    uint8_t activate
) {
    if (world == nullptr || position == nullptr || rotation == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (world->tracked_bodies.find(jolt_body_id) == world->tracked_bodies.end()) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }
    BodyInterface &bi = world->physics_system.GetBodyInterface();
    bi.SetPositionAndRotation(
        BodyID(jolt_body_id),
        to_rvec3(position),
        to_quat(rotation),
        activate ? EActivation::Activate : EActivation::DontActivate
    );
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_set_body_velocities(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    const double linear_velocity[3],
    const double angular_velocity[3]
) {
    if (world == nullptr || linear_velocity == nullptr || angular_velocity == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (world->tracked_bodies.find(jolt_body_id) == world->tracked_bodies.end()) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }
    BodyInterface &bi = world->physics_system.GetBodyInterface();
    const BodyID id(jolt_body_id);
    if (bi.GetMotionType(id) == EMotionType::Static) {
        return VECTIS_JOLT_ERR_INVALID_PARAM;
    }
    bi.SetLinearAndAngularVelocity(id, to_vec3(linear_velocity), to_vec3(angular_velocity));
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_add_force(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    const double force[3]
) {
    if (world == nullptr || force == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (world->tracked_bodies.find(jolt_body_id) == world->tracked_bodies.end()) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }
    BodyInterface &bi = world->physics_system.GetBodyInterface();
    const BodyID id(jolt_body_id);
    if (bi.GetMotionType(id) != EMotionType::Dynamic) {
        return VECTIS_JOLT_ERR_INVALID_PARAM;
    }
    bi.AddForce(id, to_vec3(force));
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_add_impulse(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    const double impulse[3]
) {
    if (world == nullptr || impulse == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (world->tracked_bodies.find(jolt_body_id) == world->tracked_bodies.end()) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }
    BodyInterface &bi = world->physics_system.GetBodyInterface();
    const BodyID id(jolt_body_id);
    if (bi.GetMotionType(id) != EMotionType::Dynamic) {
        return VECTIS_JOLT_ERR_INVALID_PARAM;
    }
    bi.AddImpulse(id, to_vec3(impulse));
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_add_torque(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    const double torque[3]
) {
    if (world == nullptr || torque == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (world->tracked_bodies.find(jolt_body_id) == world->tracked_bodies.end()) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }
    BodyInterface &bi = world->physics_system.GetBodyInterface();
    const BodyID id(jolt_body_id);
    if (bi.GetMotionType(id) != EMotionType::Dynamic) {
        return VECTIS_JOLT_ERR_INVALID_PARAM;
    }
    bi.AddTorque(id, to_vec3(torque));
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_set_body_active(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    uint8_t active
) {
    if (world == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (world->tracked_bodies.find(jolt_body_id) == world->tracked_bodies.end()) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }
    BodyInterface &bi = world->physics_system.GetBodyInterface();
    const BodyID id(jolt_body_id);
    if (bi.GetMotionType(id) == EMotionType::Static) {
        return VECTIS_JOLT_ERR_INVALID_PARAM;
    }
    if (active) {
        bi.ActivateBody(id);
    } else {
        bi.DeactivateBody(id);
    }
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_set_body_collision_layer(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    uint32_t collision_layer
) {
    if (world == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (!is_valid_layer(collision_layer)) {
        return VECTIS_JOLT_ERR_INVALID_PARAM;
    }
    if (world->tracked_bodies.find(jolt_body_id) == world->tracked_bodies.end()) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }
    BodyInterface &bi = world->physics_system.GetBodyInterface();
    bi.SetObjectLayer(BodyID(jolt_body_id), static_cast<ObjectLayer>(collision_layer));
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_shift_all_bodies(
    VectisJoltWorld *world,
    const double delta[3]
) {
    if (world == nullptr || delta == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    const RVec3 delta_r = to_rvec3(delta);
    BodyInterface &bi = world->physics_system.GetBodyInterface();
    for (uint32_t raw_id : world->tracked_bodies) {
        const BodyID id(raw_id);
        const RVec3 cur = bi.GetPosition(id);
        bi.SetPosition(id, cur + delta_r, EActivation::DontActivate);
    }
    for (auto &kv : world->characters) {
        if (kv.second.character != nullptr) {
            kv.second.character->SetPosition(kv.second.character->GetPosition() + delta_r);
        }
    }
    world->contact_listener.ShiftContacts(delta);
    world->physics_system.OptimizeBroadPhase();
    return VECTIS_JOLT_OK;
}

uint32_t vectis_jolt_contact_count(const VectisJoltWorld *world) {
    if (world == nullptr) {
        return 0;
    }
    return world->contact_listener.Count();
}

uint32_t vectis_jolt_get_contacts(
    const VectisJoltWorld *world,
    VectisContactPairC *out_contacts,
    uint32_t capacity
) {
    if (world == nullptr || out_contacts == nullptr || capacity == 0) {
        return 0;
    }
    const std::vector<VectisContactPairC> sorted = world->contact_listener.ExportCanonicalSorted();
    const uint32_t count = static_cast<uint32_t>(
        std::min<size_t>(sorted.size(), static_cast<size_t>(capacity))
    );
    if (count > 0) {
        std::memcpy(out_contacts, sorted.data(), sizeof(VectisContactPairC) * count);
    }
    return count;
}

VectisJoltStatus vectis_jolt_raycast_closest(
    const VectisJoltWorld *world,
    const double origin[3],
    const double unit_direction[3],
    double max_distance,
    uint8_t has_ignore_body,
    uint32_t ignore_jolt_body_id,
    uint8_t *out_has_hit,
    VectisRaycastHitC *out_hit
) {
    if (world == nullptr || origin == nullptr || unit_direction == nullptr ||
        out_has_hit == nullptr || out_hit == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    *out_has_hit = 0;

    const RVec3 ray_origin = to_rvec3(origin);
    const Vec3 ray_dir(
        static_cast<float>(unit_direction[0] * max_distance),
        static_cast<float>(unit_direction[1] * max_distance),
        static_cast<float>(unit_direction[2] * max_distance)
    );
    const RRayCast ray(ray_origin, ray_dir);

    RayCastSettings settings;
    settings.mBackFaceModeTriangles = EBackFaceMode::IgnoreBackFaces;
    settings.mBackFaceModeConvex = EBackFaceMode::IgnoreBackFaces;
    settings.mTreatConvexAsSolid = true;

    ClosestHitCollisionCollector<CastRayCollector> collector;
    const BroadPhaseLayerFilter bp_filter;
    const RaycastObjectLayerFilter obj_filter;

    if (has_ignore_body != 0) {
        const IgnoreSingleBodyFilter body_filter{BodyID(ignore_jolt_body_id)};
        world->physics_system.GetNarrowPhaseQuery().CastRay(
            ray, settings, collector, bp_filter, obj_filter, body_filter
        );
    } else {
        const BodyFilter body_filter;
        world->physics_system.GetNarrowPhaseQuery().CastRay(
            ray, settings, collector, bp_filter, obj_filter, body_filter
        );
    }

    if (!collector.HadHit()) {
        return VECTIS_JOLT_OK;
    }

    const RayCastResult &hit = collector.mHit;
    const BodyLockRead lock(world->physics_system.GetBodyLockInterface(), hit.mBodyID);
    if (!lock.Succeeded()) {
        return VECTIS_JOLT_OK;
    }

    const Body &body = lock.GetBody();
    const RVec3 hit_pos = ray.GetPointOnRay(hit.mFraction);
    const Vec3 normal = body.GetWorldSpaceSurfaceNormal(hit.mSubShapeID2, hit_pos);

    out_hit->user_data = body.GetUserData();
    out_hit->jolt_body_id = hit.mBodyID.GetIndexAndSequenceNumber();
    out_hit->fraction = static_cast<double>(hit.mFraction);
    out_hit->distance = static_cast<double>(hit.mFraction) * max_distance;
    from_rvec3(hit_pos, out_hit->world_point);
    from_vec3(normal, out_hit->world_normal);
    *out_has_hit = 1;
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_raycast_all(
    const VectisJoltWorld *world,
    const double origin[3],
    const double unit_direction[3],
    double max_distance,
    uint8_t has_ignore_body,
    uint32_t ignore_jolt_body_id,
    VectisRaycastHitC *out_hits,
    uint32_t capacity,
    uint32_t *out_total_hits
) {
    if (world == nullptr || origin == nullptr || unit_direction == nullptr ||
        out_total_hits == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (capacity > 0 && out_hits == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    *out_total_hits = 0;

    const RVec3 ray_origin = to_rvec3(origin);
    const Vec3 ray_dir(
        static_cast<float>(unit_direction[0] * max_distance),
        static_cast<float>(unit_direction[1] * max_distance),
        static_cast<float>(unit_direction[2] * max_distance)
    );
    const RRayCast ray(ray_origin, ray_dir);

    RayCastSettings settings;
    settings.mBackFaceModeTriangles = EBackFaceMode::IgnoreBackFaces;
    settings.mBackFaceModeConvex = EBackFaceMode::IgnoreBackFaces;
    settings.mTreatConvexAsSolid = true;

    AllHitCollisionCollector<CastRayCollector> collector;
    const BroadPhaseLayerFilter bp_filter;
    const RaycastObjectLayerFilter obj_filter;

    if (has_ignore_body != 0) {
        const IgnoreSingleBodyFilter body_filter{BodyID(ignore_jolt_body_id)};
        world->physics_system.GetNarrowPhaseQuery().CastRay(
            ray, settings, collector, bp_filter, obj_filter, body_filter
        );
    } else {
        const BodyFilter body_filter;
        world->physics_system.GetNarrowPhaseQuery().CastRay(
            ray, settings, collector, bp_filter, obj_filter, body_filter
        );
    }

    std::vector<VectisRaycastHitC> results;
    results.reserve(collector.mHits.size());
    for (const RayCastResult &hit : collector.mHits) {
        const BodyLockRead lock(world->physics_system.GetBodyLockInterface(), hit.mBodyID);
        if (!lock.Succeeded()) {
            continue;
        }
        const Body &body = lock.GetBody();
        const RVec3 hit_pos = ray.GetPointOnRay(hit.mFraction);
        const Vec3 normal = body.GetWorldSpaceSurfaceNormal(hit.mSubShapeID2, hit_pos);

        VectisRaycastHitC item{};
        item.user_data = body.GetUserData();
        item.jolt_body_id = hit.mBodyID.GetIndexAndSequenceNumber();
        item.fraction = static_cast<double>(hit.mFraction);
        item.distance = static_cast<double>(hit.mFraction) * max_distance;
        from_rvec3(hit_pos, item.world_point);
        from_vec3(normal, item.world_normal);
        results.push_back(item);
    }

    std::sort(results.begin(), results.end(), [](const VectisRaycastHitC &a, const VectisRaycastHitC &b) {
        if (a.distance != b.distance) return a.distance < b.distance;
        return a.user_data < b.user_data;
    });

    *out_total_hits = static_cast<uint32_t>(results.size());
    const uint32_t copy_count = static_cast<uint32_t>(
        std::min<size_t>(results.size(), static_cast<size_t>(capacity))
    );
    if (copy_count > 0) {
        std::memcpy(out_hits, results.data(), sizeof(VectisRaycastHitC) * copy_count);
    }
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_add_swing_twist_joint(
    VectisJoltWorld *world,
    const VectisSwingTwistDescC *desc,
    uint64_t *out_constraint_id,
    char *err_buf,
    size_t err_buf_len
) {
    if (world == nullptr || desc == nullptr || out_constraint_id == nullptr) {
        write_error(err_buf, err_buf_len, "null argument");
        return VECTIS_JOLT_ERR_NULL_ARG;
    }

    const BodyID id1(desc->body_id_1);
    const BodyID id2(desc->body_id_2);
    if (world->tracked_bodies.find(desc->body_id_1) == world->tracked_bodies.end() ||
        world->tracked_bodies.find(desc->body_id_2) == world->tracked_bodies.end()) {
        write_error(err_buf, err_buf_len, "joint references unknown body");
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }

    SwingTwistConstraintSettings settings;
    settings.mSpace = EConstraintSpace::WorldSpace;
    settings.mPosition1 = to_rvec3(desc->anchor);
    settings.mPosition2 = to_rvec3(desc->anchor);
    settings.mTwistAxis1 = to_vec3(desc->twist_axis).Normalized();
    settings.mTwistAxis2 = settings.mTwistAxis1;
    settings.mPlaneAxis1 = to_vec3(desc->plane_axis).Normalized();
    settings.mPlaneAxis2 = settings.mPlaneAxis1;
    settings.mNormalHalfConeAngle = desc->normal_half_cone_rad;
    settings.mPlaneHalfConeAngle = desc->plane_half_cone_rad;
    settings.mTwistMinAngle = desc->twist_min_rad;
    settings.mTwistMaxAngle = desc->twist_max_rad;
    settings.mMaxFrictionTorque = desc->max_friction_torque;

    const BodyLockInterfaceNoLock &lock_iface = world->physics_system.GetBodyLockInterfaceNoLock();
    Body *b1 = lock_iface.TryGetBody(id1);
    Body *b2 = lock_iface.TryGetBody(id2);
    if (b1 == nullptr || b2 == nullptr) {
        write_error(err_buf, err_buf_len, "failed to resolve joint bodies");
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }

    Ref<Constraint> constraint = settings.Create(*b1, *b2);
    if (constraint == nullptr) {
        write_error(err_buf, err_buf_len, "failed to create SwingTwistConstraint");
        return VECTIS_JOLT_ERR_CONSTRAINT_CREATE;
    }

    world->physics_system.AddConstraint(constraint);
    const uint64_t cid = world->next_constraint_id++;
    world->constraints[cid] = ConstraintEntry{constraint, desc->body_id_1, desc->body_id_2};
    *out_constraint_id = cid;
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_add_hinge_joint(
    VectisJoltWorld *world,
    const VectisHingeDescC *desc,
    uint64_t *out_constraint_id,
    char *err_buf,
    size_t err_buf_len
) {
    if (world == nullptr || desc == nullptr || out_constraint_id == nullptr) {
        write_error(err_buf, err_buf_len, "null argument");
        return VECTIS_JOLT_ERR_NULL_ARG;
    }

    const BodyID id1(desc->body_id_1);
    const BodyID id2(desc->body_id_2);
    if (world->tracked_bodies.find(desc->body_id_1) == world->tracked_bodies.end() ||
        world->tracked_bodies.find(desc->body_id_2) == world->tracked_bodies.end()) {
        write_error(err_buf, err_buf_len, "joint references unknown body");
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }

    HingeConstraintSettings settings;
    settings.mSpace = EConstraintSpace::WorldSpace;
    settings.mPoint1 = to_rvec3(desc->anchor);
    settings.mPoint2 = to_rvec3(desc->anchor);
    settings.mHingeAxis1 = to_vec3(desc->hinge_axis).Normalized();
    settings.mHingeAxis2 = settings.mHingeAxis1;
    settings.mNormalAxis1 = to_vec3(desc->normal_axis).Normalized();
    settings.mNormalAxis2 = settings.mNormalAxis1;
    settings.mLimitsMin = desc->limits_min_rad;
    settings.mLimitsMax = desc->limits_max_rad;
    settings.mMaxFrictionTorque = desc->max_friction_torque;

    const BodyLockInterfaceNoLock &lock_iface = world->physics_system.GetBodyLockInterfaceNoLock();
    Body *b1 = lock_iface.TryGetBody(id1);
    Body *b2 = lock_iface.TryGetBody(id2);
    if (b1 == nullptr || b2 == nullptr) {
        write_error(err_buf, err_buf_len, "failed to resolve joint bodies");
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }

    Ref<Constraint> constraint = settings.Create(*b1, *b2);
    if (constraint == nullptr) {
        write_error(err_buf, err_buf_len, "failed to create HingeConstraint");
        return VECTIS_JOLT_ERR_CONSTRAINT_CREATE;
    }

    world->physics_system.AddConstraint(constraint);
    const uint64_t cid = world->next_constraint_id++;
    world->constraints[cid] = ConstraintEntry{constraint, desc->body_id_1, desc->body_id_2};
    *out_constraint_id = cid;
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_remove_constraint(
    VectisJoltWorld *world,
    uint64_t constraint_id
) {
    if (world == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    auto it = world->constraints.find(constraint_id);
    if (it == world->constraints.end()) {
        return VECTIS_JOLT_ERR_CONSTRAINT_NOT_FOUND;
    }
    if (it->second.constraint != nullptr) {
        world->physics_system.RemoveConstraint(it->second.constraint.GetPtr());
    }
    world->constraints.erase(it);
    return VECTIS_JOLT_OK;
}

uint32_t vectis_jolt_total_physics_bodies(const VectisJoltWorld *world) {
    if (world == nullptr) {
        return 0;
    }
    return world->physics_system.GetNumBodies();
}

uint32_t vectis_jolt_total_constraints(const VectisJoltWorld *world) {
    if (world == nullptr) {
        return 0;
    }
    return static_cast<uint32_t>(world->constraints.size());
}

VectisJoltStatus vectis_jolt_add_vehicle(
    VectisJoltWorld *world,
    const VectisVehicleDescC *desc,
    uint32_t *out_chassis_body_id,
    char *err_buf,
    size_t err_buf_len
) {
    if (world == nullptr || desc == nullptr || out_chassis_body_id == nullptr) {
        write_error(err_buf, err_buf_len, "null argument");
        return VECTIS_JOLT_ERR_NULL_ARG;
    }

    const float hx = static_cast<float>(desc->chassis_half_extents[0]);
    const float hy = static_cast<float>(desc->chassis_half_extents[1]);
    const float hz = static_cast<float>(desc->chassis_half_extents[2]);
    const float min_ext = std::min(hx, std::min(hy, hz));
    const float convex_radius = std::min(cDefaultConvexRadius, min_ext * 0.25f);
    BoxShapeSettings box_settings(Vec3(hx, hy, hz), convex_radius);
    ShapeSettings::ShapeResult base_res = box_settings.Create();
    if (base_res.HasError()) {
        write_error(err_buf, err_buf_len, base_res.GetError().c_str());
        return VECTIS_JOLT_ERR_SHAPE_CREATE;
    }

    RefConst<Shape> chassis_shape = base_res.Get();
    const Vec3 com_offset = to_vec3(desc->center_of_mass_offset);
    if (com_offset.LengthSq() > 1.0e-12f) {
        OffsetCenterOfMassShapeSettings com_settings(com_offset, chassis_shape.GetPtr());
        ShapeSettings::ShapeResult com_res = com_settings.Create();
        if (com_res.HasError()) {
            write_error(err_buf, err_buf_len, com_res.GetError().c_str());
            return VECTIS_JOLT_ERR_SHAPE_CREATE;
        }
        chassis_shape = com_res.Get();
    }

    BodyCreationSettings bcs(
        chassis_shape,
        to_rvec3(desc->position),
        to_quat(desc->rotation),
        EMotionType::Dynamic,
        kLayerVehicle
    );
    bcs.mUserData = desc->user_data;
    bcs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
    bcs.mMassPropertiesOverride.mMass = desc->mass_kg;
    bcs.mRestitution = 0.0f;
    bcs.mFriction = 0.5f;
    bcs.mLinearDamping = 0.02f;
    bcs.mAngularDamping = 0.05f;
    bcs.mAllowSleeping = true;
    bcs.mMotionQuality = EMotionQuality::LinearCast;

    BodyInterface &bi = world->physics_system.GetBodyInterface();
    Body *chassis_body = bi.CreateBody(bcs);
    if (chassis_body == nullptr) {
        write_error(err_buf, err_buf_len, "Jolt max_bodies limit reached creating vehicle chassis");
        return VECTIS_JOLT_ERR_BODY_LIMIT;
    }
    const BodyID chassis_id = chassis_body->GetID();
    bi.AddBody(chassis_id, EActivation::Activate);

    VehicleConstraintSettings vehicle_settings;
    vehicle_settings.mUp = Vec3::sAxisY();
    vehicle_settings.mForward = Vec3::sAxisZ();
    vehicle_settings.mMaxPitchRollAngle = desc->max_pitch_roll_angle_rad;

    VehicleEntry entry{};
    entry.chassis_body_id = chassis_id.GetIndexAndSequenceNumber();

    float min_sphere_radius = 1.0e6f;
    for (int i = 0; i < 4; ++i) {
        const VectisWheelConfigC &wc = desc->wheels[i];
        Ref<WheelSettingsWV> w = new WheelSettingsWV();
        w->mPosition = to_vec3(wc.attachment_point);
        w->mSuspensionDirection = Vec3(0.0f, -1.0f, 0.0f);
        w->mSteeringAxis = Vec3(0.0f, 1.0f, 0.0f);
        w->mWheelUp = Vec3(0.0f, 1.0f, 0.0f);
        w->mWheelForward = Vec3(0.0f, 0.0f, 1.0f);
        w->mSuspensionMinLength = wc.suspension_min_length;
        w->mSuspensionMaxLength = wc.suspension_max_length;
        w->mSuspensionPreloadLength = wc.suspension_preload_length;
        w->mSuspensionSpring.mMode = ESpringMode::FrequencyAndDamping;
        w->mSuspensionSpring.mFrequency = wc.suspension_frequency;
        w->mSuspensionSpring.mDamping = wc.suspension_damping;
        w->mRadius = wc.radius;
        w->mWidth = wc.width;
        w->mMaxSteerAngle = wc.max_steer_angle_rad;
        w->mMaxBrakeTorque = wc.max_brake_torque;
        w->mMaxHandBrakeTorque = wc.max_handbrake_torque;
        w->mInertia = wc.inertia;

        // Scale Jolt's default Pacejka-like longitudinal/lateral curves cleanly.
        for (LinearCurve::Point &pt : w->mLongitudinalFriction.mPoints) {
            pt.mY *= wc.longitudinal_friction;
        }
        for (LinearCurve::Point &pt : w->mLateralFriction.mPoints) {
            pt.mY *= wc.lateral_friction;
        }

        vehicle_settings.mWheels.push_back(w.GetPtr());
        entry.wheel_min_len[i] = wc.suspension_min_length;
        entry.wheel_max_len[i] = wc.suspension_max_length;
        const float cand_r = std::min(0.5f * wc.width, 0.5f * wc.radius);
        min_sphere_radius = std::min(min_sphere_radius, cand_r);
    }

    if (desc->anti_roll_bar_stiffness > 0.0f) {
        vehicle_settings.mAntiRollBars.resize(2);
        vehicle_settings.mAntiRollBars[0].mLeftWheel = 0;
        vehicle_settings.mAntiRollBars[0].mRightWheel = 1;
        vehicle_settings.mAntiRollBars[0].mStiffness = desc->anti_roll_bar_stiffness;
        vehicle_settings.mAntiRollBars[1].mLeftWheel = 2;
        vehicle_settings.mAntiRollBars[1].mRightWheel = 3;
        vehicle_settings.mAntiRollBars[1].mStiffness = desc->anti_roll_bar_stiffness;
    }

    Ref<WheeledVehicleControllerSettings> controller = new WheeledVehicleControllerSettings();
    controller->mEngine.mMaxTorque = desc->engine_max_torque;
    controller->mEngine.mMinRPM = desc->engine_min_rpm;
    controller->mEngine.mMaxRPM = desc->engine_max_rpm;
    controller->mTransmission.mMode = ETransmissionMode::Auto;

    if (desc->drive_layout == VECTIS_DRIVE_AWD) {
        controller->mDifferentials.resize(2);
        controller->mDifferentials[0].mLeftWheel = 0;
        controller->mDifferentials[0].mRightWheel = 1;
        controller->mDifferentials[0].mDifferentialRatio = desc->differential_ratio;
        controller->mDifferentials[0].mEngineTorqueRatio = 0.5f;
        controller->mDifferentials[1].mLeftWheel = 2;
        controller->mDifferentials[1].mRightWheel = 3;
        controller->mDifferentials[1].mDifferentialRatio = desc->differential_ratio;
        controller->mDifferentials[1].mEngineTorqueRatio = 0.5f;
    } else if (desc->drive_layout == VECTIS_DRIVE_FWD) {
        controller->mDifferentials.resize(1);
        controller->mDifferentials[0].mLeftWheel = 0;
        controller->mDifferentials[0].mRightWheel = 1;
        controller->mDifferentials[0].mDifferentialRatio = desc->differential_ratio;
        controller->mDifferentials[0].mEngineTorqueRatio = 1.0f;
    } else {
        controller->mDifferentials.resize(1);
        controller->mDifferentials[0].mLeftWheel = 2;
        controller->mDifferentials[0].mRightWheel = 3;
        controller->mDifferentials[0].mDifferentialRatio = desc->differential_ratio;
        controller->mDifferentials[0].mEngineTorqueRatio = 1.0f;
    }
    vehicle_settings.mController = controller.GetPtr();

    entry.constraint = new VehicleConstraint(*chassis_body, vehicle_settings);

    if (desc->wheel_collision_mode == VECTIS_WHEEL_COLLISION_RAY) {
        entry.collision_tester = new VehicleCollisionTesterRay(kLayerVehicle);
    } else if (desc->wheel_collision_mode == VECTIS_WHEEL_COLLISION_CYLINDER) {
        entry.collision_tester = new VehicleCollisionTesterCastCylinder(kLayerVehicle, 0.1f);
    } else {
        const float sphere_r = std::max(0.05f, min_sphere_radius);
        entry.collision_tester = new VehicleCollisionTesterCastSphere(kLayerVehicle, sphere_r);
    }
    entry.constraint->SetVehicleCollisionTester(entry.collision_tester.GetPtr());

    world->physics_system.AddConstraint(entry.constraint.GetPtr());
    world->physics_system.AddStepListener(entry.constraint.GetPtr());

    const uint32_t raw_id = chassis_id.GetIndexAndSequenceNumber();
    world->tracked_bodies.insert(raw_id);
    world->vehicles[raw_id] = std::move(entry);
    *out_chassis_body_id = raw_id;
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_remove_vehicle(
    VectisJoltWorld *world,
    uint32_t chassis_body_id
) {
    if (world == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (world->vehicles.find(chassis_body_id) == world->vehicles.end()) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }
    // vectis_jolt_remove_body detaches step listener & vehicle constraint before destroying body.
    return vectis_jolt_remove_body(world, chassis_body_id);
}

VectisJoltStatus vectis_jolt_set_vehicle_input(
    VectisJoltWorld *world,
    uint32_t chassis_body_id,
    const VectisVehicleInputC *input
) {
    if (world == nullptr || input == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    auto it = world->vehicles.find(chassis_body_id);
    if (it == world->vehicles.end() || it->second.constraint == nullptr) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }

    auto *controller = static_cast<WheeledVehicleController *>(it->second.constraint->GetController());
    controller->SetDriverInput(input->throttle, input->steer, input->brake, input->handbrake);

    if (std::abs(input->throttle) > 1.0e-5f ||
        std::abs(input->steer) > 1.0e-5f ||
        input->brake > 1.0e-5f ||
        input->handbrake > 1.0e-5f) {
        world->physics_system.GetBodyInterface().ActivateBody(BodyID(chassis_body_id));
    }
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_get_vehicle_state(
    const VectisJoltWorld *world,
    uint32_t chassis_body_id,
    VectisVehicleStateC *out_state
) {
    if (world == nullptr || out_state == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    auto it = world->vehicles.find(chassis_body_id);
    if (it == world->vehicles.end() || it->second.constraint == nullptr) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }

    const BodyLockRead lock(world->physics_system.GetBodyLockInterface(), BodyID(chassis_body_id));
    if (!lock.Succeeded()) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }

    const Body &body = lock.GetBody();
    const VehicleEntry &entry = it->second;
    const VehicleConstraint *vc = entry.constraint.GetPtr();
    const auto *controller = static_cast<const WheeledVehicleController *>(vc->GetController());

    from_rvec3(body.GetPosition(), out_state->position);
    from_quat(body.GetRotation(), out_state->rotation);
    const Vec3 lin_vel = body.GetLinearVelocity();
    from_vec3(lin_vel, out_state->linear_velocity);
    from_vec3(body.GetAngularVelocity(), out_state->angular_velocity);
    out_state->speed_mps = static_cast<double>(lin_vel.Length());

    const Vec3 fwd_world = body.GetRotation() * Vec3::sAxisZ();
    out_state->forward_speed_mps = static_cast<double>(lin_vel.Dot(fwd_world));
    out_state->engine_rpm = static_cast<double>(controller->GetEngine().GetCurrentRPM());
    out_state->current_gear = controller->GetTransmission().GetCurrentGear();
    out_state->is_active = body.IsActive() ? 1u : 0u;

    const BodyLockInterfaceNoLock &lock_iface = world->physics_system.GetBodyLockInterfaceNoLock();
    for (uint i = 0; i < 4; ++i) {
        const Wheel *w = vc->GetWheel(i);
        VectisWheelStateC &ws = out_state->wheels[i];
        ws.grounded = w->HasContact() ? 1u : 0u;
        ws.suspension_length = static_cast<double>(w->GetSuspensionLength());
        const double span = static_cast<double>(entry.wheel_max_len[i] - entry.wheel_min_len[i]);
        if (span > 1.0e-6) {
            const double comp = (static_cast<double>(entry.wheel_max_len[i]) - ws.suspension_length) / span;
            ws.suspension_compression = std::clamp(comp, 0.0, 1.0);
        } else {
            ws.suspension_compression = 0.0;
        }
        ws.steer_angle_rad = static_cast<double>(w->GetSteerAngle());
        ws.rotation_angle_rad = static_cast<double>(w->GetRotationAngle());
        ws.angular_velocity = static_cast<double>(w->GetAngularVelocity());

        if (w->HasContact()) {
            from_rvec3(w->GetContactPosition(), ws.contact_position);
            from_vec3(w->GetContactNormal(), ws.contact_normal);
            const Body *contact_body = lock_iface.TryGetBody(w->GetContactBodyID());
            if (contact_body != nullptr) {
                ws.has_contact_body = 1u;
                ws.contact_user_data = contact_body->GetUserData();
            } else {
                ws.has_contact_body = 0u;
                ws.contact_user_data = 0;
            }
        } else {
            ws.has_contact_body = 0u;
            ws.contact_user_data = 0;
            for (int k = 0; k < 3; ++k) {
                ws.contact_position[k] = 0.0;
                ws.contact_normal[k] = 0.0;
            }
        }

        // Passing (-X, +Y) yields a proper det=+1 rigid transform whose neutral pose is identity [0,0,0,1].
        const RMat44 wt = vc->GetWheelWorldTransform(i, Vec3(-1.0f, 0.0f, 0.0f), Vec3::sAxisY());
        from_rvec3(wt.GetTranslation(), ws.world_position);
        from_quat(wt.GetQuaternion().Normalized(), ws.world_rotation);
    }

    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_add_character(
    VectisJoltWorld *world,
    const VectisCharacterDescC *desc,
    uint64_t *out_character_handle,
    char *err_buf,
    size_t err_buf_len
) {
    if (world == nullptr || desc == nullptr || out_character_handle == nullptr) {
        write_error(err_buf, err_buf_len, "null argument");
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (!is_valid_layer(desc->collision_layer)) {
        write_error(err_buf, err_buf_len, "invalid character collision layer");
        return VECTIS_JOLT_ERR_INVALID_PARAM;
    }

    CapsuleShapeSettings capsule_settings(desc->capsule_half_height, desc->capsule_radius);
    ShapeSettings::ShapeResult cap_res = capsule_settings.Create();
    if (cap_res.HasError()) {
        write_error(err_buf, err_buf_len, cap_res.GetError().c_str());
        return VECTIS_JOLT_ERR_SHAPE_CREATE;
    }

    // Offset capsule so its bottom sits at local (0, 0, 0) per Jolt CharacterVirtual convention.
    const float bottom_offset_y = desc->capsule_half_height + desc->capsule_radius;
    RotatedTranslatedShapeSettings rt_settings(
        Vec3(0.0f, bottom_offset_y, 0.0f),
        Quat::sIdentity(),
        cap_res.Get()
    );
    ShapeSettings::ShapeResult shape_res = rt_settings.Create();
    if (shape_res.HasError()) {
        write_error(err_buf, err_buf_len, shape_res.GetError().c_str());
        return VECTIS_JOLT_ERR_SHAPE_CREATE;
    }

    const ObjectLayer layer = static_cast<ObjectLayer>(desc->collision_layer);
    CharacterVirtualSettings settings;
    settings.mID = CharacterID(world->next_character_jolt_id++);
    settings.mMaxSlopeAngle = desc->max_slope_angle_rad;
    settings.mMass = desc->mass_kg;
    settings.mMaxStrength = desc->max_strength;
    settings.mShape = shape_res.Get();
    settings.mSupportingVolume = Plane(Vec3::sAxisY(), -desc->capsule_radius);
    settings.mInnerBodyShape = shape_res.Get();
    settings.mInnerBodyLayer = layer;
    settings.mEnhancedInternalEdgeRemoval = true;

    Ref<CharacterVirtual> ch = new CharacterVirtual(
        &settings,
        to_rvec3(desc->position),
        to_quat(desc->rotation),
        desc->user_data,
        &world->physics_system
    );

    ch->RefreshContacts(
        world->physics_system.GetDefaultBroadPhaseLayerFilter(layer),
        world->physics_system.GetDefaultLayerFilter(layer),
        {},
        {},
        *world->temp_allocator
    );

    const uint64_t handle = world->next_character_handle++;
    world->characters[handle] = CharacterEntry{
        ch,
        desc->step_up_height,
        desc->stick_to_floor_step_down,
        layer,
        desc->user_data
    };
    *out_character_handle = handle;
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_remove_character(
    VectisJoltWorld *world,
    uint64_t character_handle
) {
    if (world == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    auto it = world->characters.find(character_handle);
    if (it == world->characters.end()) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }
    if (it->second.character != nullptr) {
        const BodyID inner_id = it->second.character->GetInnerBodyID();
        if (!inner_id.IsInvalid()) {
            world->contact_listener.PurgeBody(inner_id.GetIndexAndSequenceNumber());
        }
    }
    // Erasing releases Ref<CharacterVirtual>, whose destructor removes & destroys mInnerBodyID.
    world->characters.erase(it);
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_step_character(
    VectisJoltWorld *world,
    uint64_t character_handle,
    const VectisCharacterInputC *input,
    float dt_seconds,
    VectisCharacterStateC *out_state
) {
    if (world == nullptr || input == nullptr || out_state == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    if (!std::isfinite(dt_seconds) || dt_seconds <= 0.0f) {
        return VECTIS_JOLT_ERR_INVALID_PARAM;
    }
    auto it = world->characters.find(character_handle);
    if (it == world->characters.end() || it->second.character == nullptr) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }

    CharacterEntry &entry = it->second;
    CharacterVirtual *ch = entry.character.GetPtr();

    if (input->update_rotation != 0) {
        ch->SetRotation(to_quat(input->rotation));
    }

    ch->UpdateGroundVelocity();
    const Vec3 gravity = world->physics_system.GetGravity();
    const Vec3 cur_vel = ch->GetLinearVelocity();
    const Vec3 desired_horiz(
        static_cast<float>(input->desired_velocity_xz[0]),
        0.0f,
        static_cast<float>(input->desired_velocity_xz[1])
    );

    Vec3 new_vel;
    const bool on_ground = (ch->GetGroundState() == CharacterBase::EGroundState::OnGround);
    if (on_ground && input->jump_velocity_y <= 0.0) {
        const Vec3 gvel = ch->GetGroundVelocity();
        new_vel = Vec3(
            gvel.GetX() + desired_horiz.GetX(),
            gvel.GetY(),
            gvel.GetZ() + desired_horiz.GetZ()
        );
    } else {
        const float start_vy = (on_ground && input->jump_velocity_y > 0.0)
            ? static_cast<float>(input->jump_velocity_y)
            : cur_vel.GetY();
        new_vel = Vec3(
            desired_horiz.GetX(),
            start_vy + gravity.GetY() * dt_seconds,
            desired_horiz.GetZ()
        );
    }
    ch->SetLinearVelocity(new_vel);

    CharacterVirtual::ExtendedUpdateSettings ext_settings;
    ext_settings.mStickToFloorStepDown = Vec3(0.0f, -entry.stick_to_floor_step_down, 0.0f);
    ext_settings.mWalkStairsStepUp = Vec3(0.0f, entry.step_up_height, 0.0f);

    ch->ExtendedUpdate(
        dt_seconds,
        gravity,
        ext_settings,
        world->physics_system.GetDefaultBroadPhaseLayerFilter(entry.layer),
        world->physics_system.GetDefaultLayerFilter(entry.layer),
        {},
        {},
        *world->temp_allocator
    );

    fill_character_state(entry, out_state);
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_get_character_state(
    const VectisJoltWorld *world,
    uint64_t character_handle,
    VectisCharacterStateC *out_state
) {
    if (world == nullptr || out_state == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    auto it = world->characters.find(character_handle);
    if (it == world->characters.end() || it->second.character == nullptr) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }
    fill_character_state(it->second, out_state);
    return VECTIS_JOLT_OK;
}

VectisJoltStatus vectis_jolt_set_character_position(
    VectisJoltWorld *world,
    uint64_t character_handle,
    const double position[3],
    const double rotation[4]
) {
    if (world == nullptr || position == nullptr || rotation == nullptr) {
        return VECTIS_JOLT_ERR_NULL_ARG;
    }
    auto it = world->characters.find(character_handle);
    if (it == world->characters.end() || it->second.character == nullptr) {
        return VECTIS_JOLT_ERR_BODY_NOT_FOUND;
    }
    CharacterEntry &entry = it->second;
    entry.character->SetPosition(to_rvec3(position));
    entry.character->SetRotation(to_quat(rotation));
    entry.character->RefreshContacts(
        world->physics_system.GetDefaultBroadPhaseLayerFilter(entry.layer),
        world->physics_system.GetDefaultLayerFilter(entry.layer),
        {},
        {},
        *world->temp_allocator
    );
    return VECTIS_JOLT_OK;
}

} // extern "C"
