// Copyright (c) 2023 The InterpretML Contributors
// Licensed under the MIT license.
// Author: Paul Koch <code@koch.ninja>

#ifdef BRIDGE_NEON_32

#if !defined(__aarch64__) && !defined(_M_ARM64)
// vdivq_f32, vsqrtq_f32, vzip1q_f32 and vaddvq_f32 only exist on AArch64
#error BRIDGE_NEON_32 requires an AArch64 target
#endif // !defined(__aarch64__) && !defined(_M_ARM64)

#define _CRT_SECURE_NO_DEPRECATE

#include <cmath> // exp, log
#include <limits> // numeric_limits
#include <type_traits> // is_unsigned
#include <string.h> // memcpy
#include <arm_neon.h> // SIMD.  Do not include in pch.hpp!

#include "libebm.h"
#include "logging.h"
#include "unzoned.h"

#define ZONE_neon
#include "zones.h"

#include "bridge.h"
#include "common.hpp"
#include "bridge.hpp"

#include "Registration.hpp"
#include "Objective.hpp"

#include "math.hpp"
#include "approximate_math.hpp"
#include "compute_wrapper.hpp"

namespace DEFINED_ZONE_NAME {
#ifndef DEFINED_ZONE_NAME
#error DEFINED_ZONE_NAME must be defined
#endif // DEFINED_ZONE_NAME

// NEON is part of the AArch64 baseline, so this zone needs no runtime CPU detection.
// Registers are 128 bits wide, so each pack holds 4 float32 or 4 uint32 lanes.

static constexpr size_t k_cAlignment = 16;
struct alignas(k_cAlignment) Neon_32_Float;
struct alignas(k_cAlignment) Neon_32_Int;

template<bool bNegateInput = false,
      bool bNaNPossible = true,
      bool bUnderflowPossible = true,
      bool bOverflowPossible = true>
inline Neon_32_Float Exp(const Neon_32_Float& val) noexcept;
template<bool bNegateOutput = false,
      bool bNaNPossible = true,
      bool bNegativePossible = true,
      bool bZeroPossible = true,
      bool bPositiveInfinityPossible = true>
inline Neon_32_Float Log(const Neon_32_Float& val) noexcept;

// this is super-special and included inside the zone namespace
#include "objective_registrations.hpp"

struct alignas(k_cAlignment) Neon_32_Int final {
   friend Neon_32_Float;

   using T = uint32_t;
   using TPack = uint32x4_t;
   static_assert(std::is_unsigned<T>::value, "T must be an unsigned integer type");
   static_assert(
         std::is_same<UIntBig, T>::value || std::is_same<UIntSmall, T>::value, "T must be either UIntBig or UIntSmall");
   static constexpr AccelerationFlags k_zone = AccelerationFlags_NEON;
   static constexpr int k_cSIMDShift = 2;
   static constexpr int k_cSIMDPack = 1 << k_cSIMDShift;
   static constexpr int k_cTypeShift = 2;
   static_assert(1 << k_cTypeShift == sizeof(T), "k_cTypeShift must be equivalent to the type size");

   ATTRIBUTE_WARNING_DISABLE_UNINITIALIZED_MEMBER
   inline Neon_32_Int() noexcept {}

   inline Neon_32_Int(const T& val) noexcept : m_data(vdupq_n_u32(val)) {}

   inline static Neon_32_Int Load(const T* const a) noexcept { return Neon_32_Int(vld1q_u32(a)); }

   inline void Store(T* const a) const noexcept { vst1q_u32(a, m_data); }

   inline static Neon_32_Int LoadBytes(const uint8_t* const a) noexcept {
      uint32_t packed;
      memcpy(&packed, a, sizeof(packed));
      const uint16x8_t wide = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(packed)));
      return Neon_32_Int(vmovl_u16(vget_low_u16(wide)));
   }

   template<typename TFunc> static inline void Execute(const TFunc& func, const Neon_32_Int& val0) noexcept {
      alignas(k_cAlignment) T a0[k_cSIMDPack];
      val0.Store(a0);

      // no loops because this will disable optimizations for loops in the caller
      func(0, a0[0]);
      func(1, a0[1]);
      func(2, a0[2]);
      func(3, a0[3]);
   }

   inline static Neon_32_Int MakeIndexes() noexcept {
      alignas(k_cAlignment) static constexpr T k_aIndexes[k_cSIMDPack] = {0, 1, 2, 3};
      return Load(k_aIndexes);
   }

   inline Neon_32_Int operator~() const noexcept { return Neon_32_Int(vmvnq_u32(m_data)); }

   friend inline Neon_32_Int operator==(const Neon_32_Int& left, const Neon_32_Int& right) noexcept {
      return Neon_32_Int(vceqq_u32(left.m_data, right.m_data));
   }

   inline Neon_32_Int operator+(const Neon_32_Int& other) const noexcept {
      return Neon_32_Int(vaddq_u32(m_data, other.m_data));
   }

   inline Neon_32_Int operator-(const Neon_32_Int& other) const noexcept {
      return Neon_32_Int(vsubq_u32(m_data, other.m_data));
   }

   inline Neon_32_Int operator*(const T& other) const noexcept { return Neon_32_Int(vmulq_n_u32(m_data, other)); }

   inline Neon_32_Int operator>>(int shift) const noexcept {
      // a negative shift count in vshlq_u32 is a logical right shift
      return Neon_32_Int(vshlq_u32(m_data, vdupq_n_s32(-shift)));
   }

   inline Neon_32_Int operator<<(int shift) const noexcept {
      return Neon_32_Int(vshlq_u32(m_data, vdupq_n_s32(shift)));
   }

   inline Neon_32_Int operator&(const Neon_32_Int& other) const noexcept {
      return Neon_32_Int(vandq_u32(m_data, other.m_data));
   }

   inline Neon_32_Int operator|(const Neon_32_Int& other) const noexcept {
      return Neon_32_Int(vorrq_u32(m_data, other.m_data));
   }

   friend inline Neon_32_Int IfThenElse(
         const Neon_32_Int& cmp, const Neon_32_Int& trueVal, const Neon_32_Int& falseVal) noexcept {
      return Neon_32_Int(vbslq_u32(cmp.m_data, trueVal.m_data, falseVal.m_data));
   }

   friend inline Neon_32_Int IfAdd(
         const Neon_32_Int& cmp, const Neon_32_Int& base, const Neon_32_Int& addend) noexcept {
      return base + (cmp & addend);
   }

   friend inline Neon_32_Int PermuteForInterleaf(const Neon_32_Int& val) noexcept {
      // Interleaf below uses zip1/zip2, which keep the samples in order (0,1 then 2,3), and DoubleLoad/DoubleStore
      // use the index lanes in that same order, so no permutation is needed with 4 lanes.
      return val;
   }

 private:
   inline Neon_32_Int(const TPack& data) noexcept : m_data(data) {}

   TPack m_data;
};
static_assert(std::is_standard_layout<Neon_32_Int>::value && std::is_trivially_copyable<Neon_32_Int>::value,
      "This allows offsetof, memcpy, memset, inter-language, GPU and cross-machine use where needed");

struct alignas(k_cAlignment) Neon_32_Float final {
   template<bool bNegateInput, bool bNaNPossible, bool bUnderflowPossible, bool bOverflowPossible>
   friend Neon_32_Float Exp(const Neon_32_Float& val) noexcept;
   template<bool bNegateOutput,
         bool bNaNPossible,
         bool bNegativePossible,
         bool bZeroPossible,
         bool bPositiveInfinityPossible>
   friend Neon_32_Float Log(const Neon_32_Float& val) noexcept;

   using T = float;
   using TPack = float32x4_t;
   using TInt = Neon_32_Int;
   static_assert(std::is_same<FloatBig, T>::value || std::is_same<FloatSmall, T>::value,
         "T must be either FloatBig or FloatSmall");
   static constexpr AccelerationFlags k_zone = TInt::k_zone;
   static constexpr int k_cSIMDShift = TInt::k_cSIMDShift;
   static constexpr int k_cSIMDPack = TInt::k_cSIMDPack;
   static constexpr int k_cTypeShift = TInt::k_cTypeShift;
   static_assert(1 << k_cTypeShift == sizeof(T), "k_cTypeShift must be equivalent to the type size");

   ATTRIBUTE_WARNING_DISABLE_UNINITIALIZED_MEMBER
   inline Neon_32_Float() noexcept {}

   inline Neon_32_Float(const double val) noexcept : m_data(vdupq_n_f32(static_cast<T>(val))) {}
   inline Neon_32_Float(const float val) noexcept : m_data(vdupq_n_f32(static_cast<T>(val))) {}
   inline Neon_32_Float(const int val) noexcept : m_data(vdupq_n_f32(static_cast<T>(val))) {}
   // signed conversion, matching _mm256_cvtepi32_ps in the AVX2 zone
   explicit Neon_32_Float(const Neon_32_Int& val) : m_data(vcvtq_f32_s32(vreinterpretq_s32_u32(val.m_data))) {}

   inline Neon_32_Float operator+() const noexcept { return *this; }

   inline Neon_32_Float operator-() const noexcept { return Neon_32_Float(vnegq_f32(m_data)); }

   inline Neon_32_Float operator+(const Neon_32_Float& other) const noexcept {
      return Neon_32_Float(vaddq_f32(m_data, other.m_data));
   }

   inline Neon_32_Float operator-(const Neon_32_Float& other) const noexcept {
      return Neon_32_Float(vsubq_f32(m_data, other.m_data));
   }

   inline Neon_32_Float operator*(const Neon_32_Float& other) const noexcept {
      return Neon_32_Float(vmulq_f32(m_data, other.m_data));
   }

   inline Neon_32_Float operator/(const Neon_32_Float& other) const noexcept {
      return Neon_32_Float(vdivq_f32(m_data, other.m_data));
   }

   inline Neon_32_Float& operator+=(const Neon_32_Float& other) noexcept {
      *this = (*this) + other;
      return *this;
   }

   inline Neon_32_Float& operator-=(const Neon_32_Float& other) noexcept {
      *this = (*this) - other;
      return *this;
   }

   inline Neon_32_Float& operator*=(const Neon_32_Float& other) noexcept {
      *this = (*this) * other;
      return *this;
   }

   inline Neon_32_Float& operator/=(const Neon_32_Float& other) noexcept {
      *this = (*this) / other;
      return *this;
   }

   friend inline Neon_32_Float operator+(const double val, const Neon_32_Float& other) noexcept {
      return Neon_32_Float(val) + other;
   }

   friend inline Neon_32_Float operator-(const double val, const Neon_32_Float& other) noexcept {
      return Neon_32_Float(val) - other;
   }

   friend inline Neon_32_Float operator*(const double val, const Neon_32_Float& other) noexcept {
      return Neon_32_Float(val) * other;
   }

   friend inline Neon_32_Float operator/(const double val, const Neon_32_Float& other) noexcept {
      return Neon_32_Float(val) / other;
   }

   friend inline Neon_32_Float operator+(const float val, const Neon_32_Float& other) noexcept {
      return Neon_32_Float(val) + other;
   }

   friend inline Neon_32_Float operator-(const float val, const Neon_32_Float& other) noexcept {
      return Neon_32_Float(val) - other;
   }

   friend inline Neon_32_Float operator*(const float val, const Neon_32_Float& other) noexcept {
      return Neon_32_Float(val) * other;
   }

   friend inline Neon_32_Float operator/(const float val, const Neon_32_Float& other) noexcept {
      return Neon_32_Float(val) / other;
   }

   // Friend functions of Neon_32_Float cannot use the private members of Neon_32_Int on every compiler (GCC 11
   // rejects it), so like the AVX2 zone they go through ReinterpretInt and ReinterpretFloat.
   friend inline Neon_32_Int operator==(const Neon_32_Float& left, const Neon_32_Float& right) noexcept {
      return ReinterpretInt(Neon_32_Float(vreinterpretq_f32_u32(vceqq_f32(left.m_data, right.m_data))));
   }

   friend inline Neon_32_Int operator<(const Neon_32_Float& left, const Neon_32_Float& right) noexcept {
      return ReinterpretInt(Neon_32_Float(vreinterpretq_f32_u32(vcltq_f32(left.m_data, right.m_data))));
   }

   friend inline Neon_32_Int operator<=(const Neon_32_Float& left, const Neon_32_Float& right) noexcept {
      return ReinterpretInt(Neon_32_Float(vreinterpretq_f32_u32(vcleq_f32(left.m_data, right.m_data))));
   }

   inline static Neon_32_Float Load(const T* const a) noexcept { return Neon_32_Float(vld1q_f32(a)); }

   inline void Store(T* const a) const noexcept { vst1q_f32(a, m_data); }

   template<int cShift = k_cTypeShift> inline static Neon_32_Float Load(const T* const a, const TInt& i) noexcept {
      // NEON has no gather instruction, so load each lane separately
      static_assert(0 == cShift || 1 == cShift || 2 == cShift || 3 == cShift, "matching the AVX2 gather shift sizes");
      float32x4_t ret = vdupq_n_f32(0.0f);
      ret = vld1q_lane_f32(IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 0)) << cShift), ret, 0);
      ret = vld1q_lane_f32(IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 1)) << cShift), ret, 1);
      ret = vld1q_lane_f32(IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 2)) << cShift), ret, 2);
      ret = vld1q_lane_f32(IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 3)) << cShift), ret, 3);
      return Neon_32_Float(ret);
   }

   template<int cShift>
   inline static void DoubleLoad(
         const T* const a, const Neon_32_Int& i, Neon_32_Float& ret1, Neon_32_Float& ret2) noexcept {
      // fetch the gradient and hessian together as one 64-bit load per lane
      static_assert(0 == cShift || 1 == cShift || 2 == cShift || 3 == cShift, "matching the AVX2 gather shift sizes");
      const float32x2_t v0 = vld1_f32(IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 0)) << cShift));
      const float32x2_t v1 = vld1_f32(IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 1)) << cShift));
      const float32x2_t v2 = vld1_f32(IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 2)) << cShift));
      const float32x2_t v3 = vld1_f32(IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 3)) << cShift));
      ret1 = Neon_32_Float(vcombine_f32(v0, v1));
      ret2 = Neon_32_Float(vcombine_f32(v2, v3));
   }

   template<int cShift = k_cTypeShift> inline void Store(T* const a, const TInt& i) const noexcept {
      *IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 0)) << cShift) = vgetq_lane_f32(m_data, 0);
      *IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 1)) << cShift) = vgetq_lane_f32(m_data, 1);
      *IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 2)) << cShift) = vgetq_lane_f32(m_data, 2);
      *IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 3)) << cShift) = vgetq_lane_f32(m_data, 3);
   }

   template<int cShift>
   inline static void DoubleStore(
         T* const a, const TInt& i, const Neon_32_Float& val1, const Neon_32_Float& val2) noexcept {
      vst1_f32(IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 0)) << cShift), vget_low_f32(val1.m_data));
      vst1_f32(IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 1)) << cShift), vget_high_f32(val1.m_data));
      vst1_f32(IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 2)) << cShift), vget_low_f32(val2.m_data));
      vst1_f32(IndexByte(a, static_cast<size_t>(vgetq_lane_u32(i.m_data, 3)) << cShift), vget_high_f32(val2.m_data));
   }

   inline static void Interleaf(
         const Neon_32_Float& val0, const Neon_32_Float& val1, Neon_32_Float& ret0, Neon_32_Float& ret1) noexcept {
      // ret0 = {val0[0], val1[0], val0[1], val1[1]}, ret1 = {val0[2], val1[2], val0[3], val1[3]}
      ret0 = Neon_32_Float(vzip1q_f32(val0.m_data, val1.m_data));
      ret1 = Neon_32_Float(vzip2q_f32(val0.m_data, val1.m_data));
   }

   template<typename TFunc>
   friend inline Neon_32_Float ApplyFunc(const TFunc& func, const Neon_32_Float& val) noexcept {
      alignas(k_cAlignment) T aTemp[k_cSIMDPack];
      val.Store(aTemp);

      aTemp[0] = func(aTemp[0]);
      aTemp[1] = func(aTemp[1]);
      aTemp[2] = func(aTemp[2]);
      aTemp[3] = func(aTemp[3]);

      return Load(aTemp);
   }

   template<typename TFunc> static inline void Execute(const TFunc& func) noexcept {
      func(0);
      func(1);
      func(2);
      func(3);
   }

   template<typename TFunc> static inline void Execute(const TFunc& func, const Neon_32_Float& val0) noexcept {
      alignas(k_cAlignment) T a0[k_cSIMDPack];
      val0.Store(a0);

      func(0, a0[0]);
      func(1, a0[1]);
      func(2, a0[2]);
      func(3, a0[3]);
   }

   template<typename TFunc>
   static inline void Execute(const TFunc& func, const Neon_32_Float& val0, const Neon_32_Float& val1) noexcept {
      alignas(k_cAlignment) T a0[k_cSIMDPack];
      val0.Store(a0);
      alignas(k_cAlignment) T a1[k_cSIMDPack];
      val1.Store(a1);

      func(0, a0[0], a1[0]);
      func(1, a0[1], a1[1]);
      func(2, a0[2], a1[2]);
      func(3, a0[3], a1[3]);
   }

   template<typename TFunc>
   static inline void Execute(const TFunc& func, const Neon_32_Int& val0, const Neon_32_Float& val1) noexcept {
      alignas(k_cAlignment) TInt::T a0[k_cSIMDPack];
      val0.Store(a0);
      alignas(k_cAlignment) T a1[k_cSIMDPack];
      val1.Store(a1);

      func(0, a0[0], a1[0]);
      func(1, a0[1], a1[1]);
      func(2, a0[2], a1[2]);
      func(3, a0[3], a1[3]);
   }

   template<typename TFunc>
   static inline void Execute(
         const TFunc& func, const Neon_32_Int& val0, const Neon_32_Float& val1, const Neon_32_Float& val2) noexcept {
      alignas(k_cAlignment) TInt::T a0[k_cSIMDPack];
      val0.Store(a0);
      alignas(k_cAlignment) T a1[k_cSIMDPack];
      val1.Store(a1);
      alignas(k_cAlignment) T a2[k_cSIMDPack];
      val2.Store(a2);

      func(0, a0[0], a1[0], a2[0]);
      func(1, a0[1], a1[1], a2[1]);
      func(2, a0[2], a1[2], a2[2]);
      func(3, a0[3], a1[3], a2[3]);
   }

   template<typename TFunc>
   static inline void Execute(const TFunc& func,
         const Neon_32_Int& val0,
         const Neon_32_Float& val1,
         const Neon_32_Float& val2,
         const Neon_32_Float& val3) noexcept {
      alignas(k_cAlignment) TInt::T a0[k_cSIMDPack];
      val0.Store(a0);
      alignas(k_cAlignment) T a1[k_cSIMDPack];
      val1.Store(a1);
      alignas(k_cAlignment) T a2[k_cSIMDPack];
      val2.Store(a2);
      alignas(k_cAlignment) T a3[k_cSIMDPack];
      val3.Store(a3);

      func(0, a0[0], a1[0], a2[0], a3[0]);
      func(1, a0[1], a1[1], a2[1], a3[1]);
      func(2, a0[2], a1[2], a2[2], a3[2]);
      func(3, a0[3], a1[3], a2[3], a3[3]);
   }

   template<typename TFunc>
   static inline void Execute(const TFunc& func,
         const Neon_32_Int& val0,
         const Neon_32_Int& val1,
         const Neon_32_Float& val2,
         const Neon_32_Float& val3) noexcept {
      alignas(k_cAlignment) TInt::T a0[k_cSIMDPack];
      val0.Store(a0);
      alignas(k_cAlignment) TInt::T a1[k_cSIMDPack];
      val1.Store(a1);
      alignas(k_cAlignment) T a2[k_cSIMDPack];
      val2.Store(a2);
      alignas(k_cAlignment) T a3[k_cSIMDPack];
      val3.Store(a3);

      func(0, a0[0], a1[0], a2[0], a3[0]);
      func(1, a0[1], a1[1], a2[1], a3[1]);
      func(2, a0[2], a1[2], a2[2], a3[2]);
      func(3, a0[3], a1[3], a2[3], a3[3]);
   }

   template<typename TFunc>
   static inline void Execute(const TFunc& func,
         const Neon_32_Int& val0,
         const Neon_32_Int& val1,
         const Neon_32_Float& val2,
         const Neon_32_Float& val3,
         const Neon_32_Float& val4) noexcept {
      alignas(k_cAlignment) TInt::T a0[k_cSIMDPack];
      val0.Store(a0);
      alignas(k_cAlignment) TInt::T a1[k_cSIMDPack];
      val1.Store(a1);
      alignas(k_cAlignment) T a2[k_cSIMDPack];
      val2.Store(a2);
      alignas(k_cAlignment) T a3[k_cSIMDPack];
      val3.Store(a3);
      alignas(k_cAlignment) T a4[k_cSIMDPack];
      val4.Store(a4);

      func(0, a0[0], a1[0], a2[0], a3[0], a4[0]);
      func(1, a0[1], a1[1], a2[1], a3[1], a4[1]);
      func(2, a0[2], a1[2], a2[2], a3[2], a4[2]);
      func(3, a0[3], a1[3], a2[3], a3[3], a4[3]);
   }

   friend inline Neon_32_Float IfThenElse(
         const Neon_32_Int& cmp, const Neon_32_Float& trueVal, const Neon_32_Float& falseVal) noexcept {
      return Neon_32_Float(
            vbslq_f32(vreinterpretq_u32_f32(ReinterpretFloat(cmp).m_data), trueVal.m_data, falseVal.m_data));
   }

   friend inline Neon_32_Float IfAdd(
         const Neon_32_Int& cmp, const Neon_32_Float& base, const Neon_32_Float& addend) noexcept {
      return base + ReinterpretFloat(cmp & ReinterpretInt(addend));
   }

   friend inline Neon_32_Int IsNaN(const Neon_32_Float& cmp) noexcept {
      return ReinterpretInt(Neon_32_Float(vreinterpretq_f32_u32(vmvnq_u32(vceqq_f32(cmp.m_data, cmp.m_data)))));
   }

   static inline Neon_32_Int ReinterpretInt(const Neon_32_Float& val) noexcept {
      return Neon_32_Int(vreinterpretq_u32_f32(val.m_data));
   }

   static inline Neon_32_Float ReinterpretFloat(const Neon_32_Int& val) noexcept {
      return Neon_32_Float(vreinterpretq_f32_u32(val.m_data));
   }

   friend inline Neon_32_Float Round(const Neon_32_Float& val) noexcept {
      // round to nearest, ties to even, like _MM_FROUND_TO_NEAREST_INT
      return Neon_32_Float(vrndnq_f32(val.m_data));
   }

   friend inline Neon_32_Float Abs(const Neon_32_Float& val) noexcept { return Neon_32_Float(vabsq_f32(val.m_data)); }

   friend inline Neon_32_Float FastApproxReciprocal(const Neon_32_Float& val) noexcept {
#ifdef FAST_DIVISION
      // vrecpeq_f32 is only accurate to about 8 bits, so one Newton-Raphson step brings it to about 16 bits,
      // which is closer to the 12 bits of _mm256_rcp_ps in the AVX2 zone
      const float32x4_t estimate = vrecpeq_f32(val.m_data);
      return Neon_32_Float(vmulq_f32(vrecpsq_f32(val.m_data, estimate), estimate));
#else // FAST_DIVISION
      return Neon_32_Float(1.0) / val;
#endif // FAST_DIVISION
   }

   friend inline Neon_32_Float FastApproxDivide(const Neon_32_Float& dividend, const Neon_32_Float& divisor) noexcept {
#ifdef FAST_DIVISION
      return dividend * FastApproxReciprocal(divisor);
#else // FAST_DIVISION
      return dividend / divisor;
#endif // FAST_DIVISION
   }

   friend inline Neon_32_Float FusedMultiplyAdd(
         const Neon_32_Float& mul1, const Neon_32_Float& mul2, const Neon_32_Float& add) noexcept {
      // equivalent to: mul1 * mul2 + add
      return Neon_32_Float(vfmaq_f32(add.m_data, mul1.m_data, mul2.m_data));
   }

   friend inline Neon_32_Float FusedNegateMultiplyAdd(
         const Neon_32_Float& mul1, const Neon_32_Float& mul2, const Neon_32_Float& add) noexcept {
      // equivalent to: -(mul1 * mul2) + add
      return Neon_32_Float(vfmsq_f32(add.m_data, mul1.m_data, mul2.m_data));
   }

   friend inline Neon_32_Float FusedMultiplySubtract(
         const Neon_32_Float& mul1, const Neon_32_Float& mul2, const Neon_32_Float& subtract) noexcept {
      // equivalent to: mul1 * mul2 - subtract
      return Neon_32_Float(vfmaq_f32(vnegq_f32(subtract.m_data), mul1.m_data, mul2.m_data));
   }

   friend inline Neon_32_Float Sqrt(const Neon_32_Float& val) noexcept { return Neon_32_Float(vsqrtq_f32(val.m_data)); }

   template<bool bUseApprox,
         bool bNegateInput = false,
         bool bNaNPossible = true,
         bool bUnderflowPossible = true,
         bool bOverflowPossible = true,
         bool bSpecialCaseZero = false,
         typename std::enable_if<!bUseApprox, int>::type = 0>
   static inline Neon_32_Float ApproxExp(const Neon_32_Float& val,
         const int32_t addExpSchraudolphTerm = k_expTermZeroMeanErrorForSoftmaxWithZeroedLogit) noexcept {
      UNUSED(addExpSchraudolphTerm);
      return Exp<bNegateInput, bNaNPossible, bUnderflowPossible, bOverflowPossible>(val);
   }

   template<bool bUseApprox,
         bool bNegateInput = false,
         bool bNaNPossible = true,
         bool bUnderflowPossible = true,
         bool bOverflowPossible = true,
         bool bSpecialCaseZero = false,
         typename std::enable_if<bUseApprox, int>::type = 0>
   static inline Neon_32_Float ApproxExp(const Neon_32_Float& val,
         const int32_t addExpSchraudolphTerm = k_expTermZeroMeanErrorForSoftmaxWithZeroedLogit) noexcept {
      // This code will make no sense until you read the Nicol N. Schraudolph paper:
      // https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.9.4508&rep=rep1&type=pdf
      // and also see approximate_math.hpp
      static constexpr float signedExpMultiple = bNegateInput ? -k_expMultiple : k_expMultiple;
#ifdef EXP_INT_SIMD
      const float32x4_t product = (val * signedExpMultiple).m_data;
      const int32x4_t retInt = vaddq_s32(vcvtq_s32_f32(product), vdupq_n_s32(addExpSchraudolphTerm));
#else // EXP_INT_SIMD
      const float32x4_t retFloat =
            FusedMultiplyAdd(val, signedExpMultiple, static_cast<T>(addExpSchraudolphTerm)).m_data;
      // vcvtq_s32_f32 truncates toward zero, like _mm256_cvttps_epi32
      const int32x4_t retInt = vcvtq_s32_f32(retFloat);
#endif // EXP_INT_SIMD
      Neon_32_Float result = Neon_32_Float(vreinterpretq_f32_s32(retInt));
      if(bSpecialCaseZero) {
         result = IfThenElse(0.0 == val, 1.0, result);
      }
      if(bOverflowPossible) {
         if(bNegateInput) {
            result = IfThenElse(val < static_cast<T>(-k_expOverflowPoint), std::numeric_limits<T>::infinity(), result);
         } else {
            result = IfThenElse(static_cast<T>(k_expOverflowPoint) < val, std::numeric_limits<T>::infinity(), result);
         }
      }
      if(bUnderflowPossible) {
         if(bNegateInput) {
            result = IfThenElse(static_cast<T>(-k_expUnderflowPoint) < val, 0.0, result);
         } else {
            result = IfThenElse(val < static_cast<T>(k_expUnderflowPoint), 0.0, result);
         }
      }
      if(bNaNPossible) {
         result = IfThenElse(IsNaN(val), val, result);
      }
      return result;
   }

   template<bool bUseApprox,
         bool bNegateOutput = false,
         bool bNaNPossible = true,
         bool bNegativePossible = true,
         bool bZeroPossible = true, // if false, positive zero returns a big negative number, negative zero returns a
                                    // big positive number
         bool bPositiveInfinityPossible = true, // if false, +inf returns a big positive number.  If val can be a
                                                // double that is above the largest representable float, then setting
                                                // this is necessary to avoid undefined behavior
         typename std::enable_if<!bUseApprox, int>::type = 0>
   static inline Neon_32_Float ApproxLog(
         const Neon_32_Float& val, const float addLogSchraudolphTerm = k_logTermLowerBoundInputCloseToOne) noexcept {
      UNUSED(addLogSchraudolphTerm);
      return Log<bNegateOutput, bNaNPossible, bNegativePossible, bZeroPossible, bPositiveInfinityPossible>(val);
   }

   template<bool bUseApprox,
         bool bNegateOutput = false,
         bool bNaNPossible = true,
         bool bNegativePossible = true,
         bool bZeroPossible = true, // if false, positive zero returns a big negative number, negative zero returns a
                                    // big positive number
         bool bPositiveInfinityPossible = true, // if false, +inf returns a big positive number.  If val can be a
                                                // double that is above the largest representable float, then setting
                                                // this is necessary to avoid undefined behavior
         typename std::enable_if<bUseApprox, int>::type = 0>
   static inline Neon_32_Float ApproxLog(
         const Neon_32_Float& val, const float addLogSchraudolphTerm = k_logTermLowerBoundInputCloseToOne) noexcept {
      // This code will make no sense until you read the Nicol N. Schraudolph paper:
      // https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.9.4508&rep=rep1&type=pdf
      // and also see approximate_math.hpp
      Neon_32_Float result = Neon_32_Float(vcvtq_f32_s32(vreinterpretq_s32_f32(val.m_data)));
      if(bNaNPossible) {
         if(bPositiveInfinityPossible) {
            result = IfThenElse(val < std::numeric_limits<T>::infinity(), result, val);
         } else {
            result = IfThenElse(IsNaN(val), val, result);
         }
      } else {
         if(bPositiveInfinityPossible) {
            result = IfThenElse(std::numeric_limits<T>::infinity() == val, val, result);
         }
      }
      if(bNegateOutput) {
         result = FusedMultiplyAdd(result, -k_logMultiple, -addLogSchraudolphTerm);
      } else {
         result = FusedMultiplyAdd(result, k_logMultiple, addLogSchraudolphTerm);
      }
      if(bZeroPossible) {
         result = IfThenElse(val < std::numeric_limits<T>::min(),
               bNegateOutput ? std::numeric_limits<T>::infinity() : -std::numeric_limits<T>::infinity(),
               result);
      }
      if(bNegativePossible) {
         result = IfThenElse(val < T{0}, std::numeric_limits<T>::quiet_NaN(), result);
      }
      return result;
   }

   friend inline T Sum(const Neon_32_Float& val) noexcept { return vaddvq_f32(val.m_data); }

   template<typename TObjective,
         bool bCollapsed,
         bool bValidation,
         bool bWeight,
         bool bHessian,
         bool bUseApprox,
         size_t cCompilerScores>
   INLINE_RELEASE_TEMPLATED static ErrorEbm OperatorApplyUpdate(
         const Objective* const pObjective, ApplyUpdateBridge* const pData) noexcept {
      ErrorEbm error = Error_None;
      RemoteApplyUpdate<TObjective, bCollapsed, bValidation, bWeight, bHessian, bUseApprox, cCompilerScores>(
            pObjective, pData, &error);
      return error;
   }

   template<bool bHessian, bool bWeight, bool bCollapsed, size_t cCompilerScores, bool bParallel>
   INLINE_RELEASE_TEMPLATED static ErrorEbm OperatorBinSumsBoosting(BinSumsBoostingBridge* const pParams) noexcept {
      RemoteBinSumsBoosting<Neon_32_Float, bHessian, bWeight, bCollapsed, cCompilerScores, bParallel>(pParams);
      return Error_None;
   }

   template<bool bHessian, bool bWeight, size_t cCompilerScores, size_t cCompilerDimensions>
   INLINE_RELEASE_TEMPLATED static ErrorEbm OperatorBinSumsInteraction(
         BinSumsInteractionBridge* const pParams) noexcept {
      RemoteBinSumsInteraction<Neon_32_Float, bHessian, bWeight, cCompilerScores, cCompilerDimensions>(pParams);
      return Error_None;
   }

 private:
   inline Neon_32_Float(const TPack& data) noexcept : m_data(data) {}

   TPack m_data;
};
static_assert(std::is_standard_layout<Neon_32_Float>::value && std::is_trivially_copyable<Neon_32_Float>::value,
      "This allows offsetof, memcpy, memset, inter-language, GPU and cross-machine use where needed");

template<bool bNegateInput, bool bNaNPossible, bool bUnderflowPossible, bool bOverflowPossible>
inline Neon_32_Float Exp(const Neon_32_Float& val) noexcept {
   return Exp32<Neon_32_Float, bNegateInput, bNaNPossible, bUnderflowPossible, bOverflowPossible>(val);
}

template<bool bNegateOutput,
      bool bNaNPossible,
      bool bNegativePossible,
      bool bZeroPossible,
      bool bPositiveInfinityPossible>
inline Neon_32_Float Log(const Neon_32_Float& val) noexcept {
   return Log32<Neon_32_Float,
         bNegateOutput,
         bNaNPossible,
         bNegativePossible,
         bZeroPossible,
         bPositiveInfinityPossible>(val);
}

INTERNAL_IMPORT_EXPORT_BODY ErrorEbm ApplyUpdate_Neon_32(
      const ObjectiveWrapper* const pObjectiveWrapper, ApplyUpdateBridge* const pData) {
   const Objective* const pObjective = static_cast<const Objective*>(pObjectiveWrapper->m_pObjective);
   const APPLY_UPDATE_CPP pApplyUpdateCpp =
         (static_cast<FunctionPointersCpp*>(pObjectiveWrapper->m_pFunctionPointersCpp))->m_pApplyUpdateCpp;

   // all our memory should be aligned. It is required by SIMD for correctness or performance
   EBM_ASSERT(IsAligned(pData->m_aMulticlassMidwayTemp));
   EBM_ASSERT(IsAligned(pData->m_aUpdateTensorScores));
   EBM_ASSERT(IsAligned(pData->m_aPacked));
   EBM_ASSERT(IsAligned(pData->m_aTargets));
   EBM_ASSERT(IsAligned(pData->m_aWeights));
   EBM_ASSERT(IsAligned(pData->m_aSampleScores));
   EBM_ASSERT(IsAligned(pData->m_aGradientsAndHessians));

   return (*pApplyUpdateCpp)(pObjective, pData);
}

INTERNAL_IMPORT_EXPORT_BODY ErrorEbm BinSumsBoosting_Neon_32(
      const ObjectiveWrapper* const pObjectiveWrapper, BinSumsBoostingBridge* const pParams) {
   const BIN_SUMS_BOOSTING_CPP pBinSumsBoostingCpp =
         (static_cast<FunctionPointersCpp*>(pObjectiveWrapper->m_pFunctionPointersCpp))->m_pBinSumsBoostingCpp;

   // all our memory should be aligned. It is required by SIMD for correctness or performance
   EBM_ASSERT(IsAligned(pParams->m_aGradientsAndHessians));
   EBM_ASSERT(IsAligned(pParams->m_aWeights));
   EBM_ASSERT(IsAligned(pParams->m_aPacked));
   EBM_ASSERT(IsAligned(pParams->m_aFastBins));

   return (*pBinSumsBoostingCpp)(pParams);
}

INTERNAL_IMPORT_EXPORT_BODY ErrorEbm BinSumsInteraction_Neon_32(
      const ObjectiveWrapper* const pObjectiveWrapper, BinSumsInteractionBridge* const pParams) {
   const BIN_SUMS_INTERACTION_CPP pBinSumsInteractionCpp =
         (static_cast<FunctionPointersCpp*>(pObjectiveWrapper->m_pFunctionPointersCpp))->m_pBinSumsInteractionCpp;

#ifndef NDEBUG
   // all our memory should be aligned. It is required by SIMD for correctness or performance
   EBM_ASSERT(IsAligned(pParams->m_aGradientsAndHessians));
   EBM_ASSERT(IsAligned(pParams->m_aWeights));
   EBM_ASSERT(IsAligned(pParams->m_aFastBins));
   for(size_t iDebug = 0; iDebug < pParams->m_cRuntimeRealDimensions; ++iDebug) {
      EBM_ASSERT(IsAligned(pParams->m_aaPacked[iDebug]));
   }
#endif // NDEBUG

   return (*pBinSumsInteractionCpp)(pParams);
}

INTERNAL_IMPORT_EXPORT_BODY ErrorEbm CreateObjective_Neon_32(const Config* const pConfig,
      const char* const sObjective,
      const char* const sObjectiveEnd,
      ObjectiveWrapper* const pObjectiveWrapperOut) {
   pObjectiveWrapperOut->m_pApplyUpdateC = ApplyUpdate_Neon_32;
   pObjectiveWrapperOut->m_pBinSumsBoostingC = BinSumsBoosting_Neon_32;
   pObjectiveWrapperOut->m_pBinSumsInteractionC = BinSumsInteraction_Neon_32;
   ErrorEbm error = ComputeWrapper<Neon_32_Float>::FillWrapper(pObjectiveWrapperOut);
   if(Error_None != error) {
      return error;
   }
   return Objective::CreateObjective<Neon_32_Float>(pConfig, sObjective, sObjectiveEnd, pObjectiveWrapperOut);
}

} // namespace DEFINED_ZONE_NAME

#endif // BRIDGE_NEON_32
