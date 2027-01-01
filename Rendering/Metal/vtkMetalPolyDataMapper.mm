// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause

#include "vtkMetalPolyDataMapper.h"

#include "vtkMetalRenderWindow.h"
#include "vtkMetalRenderer.h"
#include "vtkMetalHardwareSelector.h"
#include "vtkMetalPickTypes.h"
#include "vtkMetalCamera.h"
#include "vtkMetalShaders.h"
#include "vtkMetalProfiler.h"
#include "vtkObjectFactory.h"
#include "vtkOverrideAttribute.h"
#include "vtkPolyData.h"
#include "vtkCellArray.h"
#include "vtkCellData.h"
#include "vtkPointData.h"
#include "vtkImageData.h"
#include "vtkProperty.h"
#include "vtkActor.h"
#include "vtkShaderProperty.h"
#include "vtkRenderer.h"
#include "vtkRenderWindow.h"
#include "vtkInformation.h"
#include "vtkExecutive.h"
#include "vtkDemandDrivenPipeline.h"
#include "vtkFloatArray.h"
#include "vtkDoubleArray.h"
#include "vtkUnsignedCharArray.h"
#include "vtkLight.h"
#include "vtkLightCollection.h"
#include "vtkCamera.h"
#include "vtkMatrix3x3.h"
#include "vtkMatrix4x4.h"
#include "vtkTransform.h"
#include "vtkMath.h"
#include "vtkMapper.h"
#include "vtkScalarsToColors.h"
#include "vtkNew.h"
#include "vtkPlaneCollection.h"
#include "vtkPlane.h"
#include "vtkTexture.h"
#include "vtkDataObject.h"
#include "vtkPoints.h"
#include "vtkDataArray.h"
#include "vtkSmartPointer.h"
#include "vtkWeakPointer.h"

#import <Metal/Metal.h>

#include <unordered_map>
#import <QuartzCore/CAMetalLayer.h>

#include <cstring>
#include <map>
#include <memory>
#include <vector>
#include <cmath>
#include <variant>
#include <utility>
#include <algorithm>
#include <cctype>

// MRC ownership helpers for Objective-C manual retain/release
#include "vtkMetalMRC.h"

namespace
{

// Debug-only env flags. Cached on first use: these sit in per-actor hot paths
// (bundle replay/rebuild, uniform sync) where getenv()'s process-wide env lock
// costs real cycles on draw-call-bound scenes.
bool DebugEdgeEnabled()
{
  static const bool enabled = getenv("DBG_EDGE") != nullptr;
  return enabled;
}
bool DebugTextureMappedGeometryEnabled()
{
  static const bool enabled = getenv("DBG_TMG") != nullptr;
  return enabled;
}

struct EdgeKey
{
    vtkIdType A;
    vtkIdType B;

    bool operator==(const EdgeKey& other) const
    {
        return A == other.A && B == other.B;
    }
};

struct EdgeKeyHash
{
    size_t operator()(const EdgeKey& k) const
    {
        auto h1 = std::hash<vtkIdType>{}(k.A);
        auto h2 = std::hash<vtkIdType>{}(k.B);
        return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
    }
};

inline EdgeKey MakeEdgeKey(vtkIdType a, vtkIdType b)
{
    if (a > b)
    {
        std::swap(a, b);
    }
    return EdgeKey{ a, b };
}

// Read the first three components of a tuple into out[3], zero-filling any
// components the array does not provide. Unlike GetTuple into a fixed 3-element
// buffer this cannot overflow when the array has more than three components.
inline void GetTuple3(vtkDataArray* array, vtkIdType tuple, double out[3])
{
    out[0] = out[1] = out[2] = 0.0;
    if (!array)
    {
        return;
    }
    const int ncomp = array->GetNumberOfComponents();
    const double* src = array->GetTuple(tuple);
    const int n = std::min(ncomp, 3);
    for (int c = 0; c < n; ++c)
    {
        out[c] = src[c];
    }
}

// NSError's localizedDescription is nil when no error was set (e.g. a failed
// newFunctionWithName: that did not populate NSError). Streaming the resulting
// nullptr into vtkErrorMacro -> strlen(nullptr) crashes on libc++, so always
// return a valid C string.
const char* MetalErrorDescription(NSError* error)
{
    return error ? [[error localizedDescription] UTF8String] : "unknown Metal error";
}

// ---------------------------------------------------------------------------
// Per-actor shader replacement support (the Metal analog of the OpenGL
// backend's GLSL //VTK:: substitution).
//
// The Metal backend compiles one monolithic MSL source (MetalShaders.metal).
// A user's shader replacements (vtkShaderProperty::AddVertexShaderReplacement
// / AddFragmentShaderReplacement) are string substitutions over that source,
// targeting the //VTK:: marker tokens embedded in the surface shaders. Because
// the same token text is used by both vertex and fragment bodies (as in GLSL),
// every token occurrence is classified by the scope of the function it sits
// in: a Vertex-type replacement only rewrites top-level (struct) and vertex
// occurrences, and a Fragment-type replacement only rewrites fragment
// occurrences. A replacement whose original token never appears in its scope
// is a harmless no-op (matching vtkShaderProgram::Substitute).
// ---------------------------------------------------------------------------
enum class ShaderScope
{
  TopLevel,
  Vertex,
  Fragment,
  Other
};

enum : uint32_t
{
  kScopeTopLevel = 1u << 0,
  kScopeVertex = 1u << 1,
  kScopeFragment = 1u << 2
};

static std::string TrimCopy(const std::string& s)
{
  const size_t b = s.find_first_not_of(" \t");
  if (b == std::string::npos)
  {
    return std::string();
  }
  const size_t e = s.find_last_not_of(" \t");
  return s.substr(b, e - b + 1);
}

// Classify every line of the MSL source as top-level / vertex / fragment /
// other. A function header is a line starting with `vertex`, `fragment` or
// `kernel`, or an `inline` function preceded by a `// VTK-METAL-SCOPE: <s>`
// marker comment. The header may span lines up to the `{` that opens the
// body; the body runs to the matching closing brace (brace counted).
static std::vector<ShaderScope> ComputeLineScopes(const std::string& source)
{
  std::vector<std::string> lines;
  {
    std::string cur;
    for (char c : source)
    {
      if (c == '\n')
      {
        lines.push_back(cur);
        cur.clear();
      }
      else
      {
        cur.push_back(c);
      }
    }
    if (!cur.empty())
    {
      lines.push_back(cur);
    }
  }

  std::vector<ShaderScope> scopes(lines.size(), ShaderScope::TopLevel);
  ShaderScope pending = ShaderScope::TopLevel;
  const size_t n = lines.size();
  for (size_t i = 0; i < n; ++i)
  {
    const std::string t = TrimCopy(lines[i]);

    // Explicit scope marker for inline helper functions.
    if (t.compare(0, 19, "// VTK-METAL-SCOPE:") == 0)
    {
      if (t.find("fragment") != std::string::npos)
      {
        pending = ShaderScope::Fragment;
      }
      else if (t.find("vertex") != std::string::npos)
      {
        pending = ShaderScope::Vertex;
      }
      continue;
    }

    ShaderScope funcScope = ShaderScope::Other;
    bool isFunctionHeader = false;
    if (t.compare(0, 7, "vertex ") == 0)
    {
      funcScope = ShaderScope::Vertex;
      isFunctionHeader = true;
    }
    else if (t.compare(0, 9, "fragment ") == 0)
    {
      funcScope = ShaderScope::Fragment;
      isFunctionHeader = true;
    }
    else if (t.compare(0, 7, "kernel ") == 0)
    {
      // Kernels are neither vertex nor fragment scope. Mark their bodies as
      // Other (not TopLevel) so top-level replacements are not injected into
      // compute kernel bodies.
      funcScope = ShaderScope::Other;
      isFunctionHeader = true;
    }
    else if (t.compare(0, 7, "inline ") == 0 && pending != ShaderScope::TopLevel)
    {
      funcScope = pending;
      isFunctionHeader = true;
    }

    if (isFunctionHeader || pending != ShaderScope::TopLevel)
    {
      // A function header starts here (it may span multiple lines). Find the
      // line holding the `{` that opens the body, then mark every line through
      // the matching closing brace with the function's scope.
      size_t body = i;
      while (body < n && lines[body].find('{') == std::string::npos)
      {
        ++body;
      }
      if (body < n)
      {
        int depth = 0;
        size_t li = body;
        for (; li < n; ++li)
        {
          scopes[li] = funcScope;
          for (char c : lines[li])
          {
            if (c == '{')
            {
              ++depth;
            }
            else if (c == '}')
            {
              --depth;
            }
          }
          if (depth == 0)
          {
            break;
          }
        }
        // Skip past the whole body instead of rewinding to the opening brace,
        // so we do not re-scan function interiors as top-level candidates.
        i = li;
      }
    }
    pending = ShaderScope::TopLevel;
  }
  return scopes;
}

// Apply one replacement to the in-scope source lines. Lines are edited in
// place: the line count (and therefore scope alignment) is preserved because
// replacement values never contain newlines that need re-splitting, and the
// original token text never spans a line. With replaceAll=false only the first
// matching occurrence across all in-scope lines is replaced.
static void ReplaceInScope(std::vector<std::string>& lines,
  const std::vector<ShaderScope>& scopes, const std::string& original,
  const std::string& replacement, bool replaceAll, uint32_t scopeMask)
{
  bool firstReplaced = false;
  for (size_t i = 0; i < lines.size(); ++i)
  {
    uint32_t lineMask = 0;
    switch (scopes[i])
    {
      case ShaderScope::TopLevel:
        lineMask = kScopeTopLevel;
        break;
      case ShaderScope::Vertex:
        lineMask = kScopeVertex;
        break;
      case ShaderScope::Fragment:
        lineMask = kScopeFragment;
        break;
      default:
        break;
    }
    if ((lineMask & scopeMask) == 0)
    {
      continue;
    }

    std::string& line = lines[i];
    size_t pos = 0;
    while ((pos = line.find(original, pos)) != std::string::npos)
    {
      if (!replaceAll && firstReplaced)
      {
        return;
      }
      line.replace(pos, original.size(), replacement);
      pos += replacement.size();
      if (!replaceAll)
      {
        firstReplaced = true;
        return;
      }
    }
  }
}

// The scope of the first line (within `scopeMask`) that contains `original`.
// Used to translate a replacement value with the rules of the location it will
// actually be injected into (e.g. `//VTK::Normal::Dec` lives only in the
// top-level struct, while `//VTK::Normal::Impl` lives in the vertex and
// fragment bodies).
static ShaderScope FindTokenScope(const std::vector<std::string>& lines,
  const std::vector<ShaderScope>& scopes, const std::string& original, uint32_t scopeMask)
{
  for (size_t i = 0; i < lines.size(); ++i)
  {
    uint32_t lineMask = 0;
    switch (scopes[i])
    {
      case ShaderScope::TopLevel:
        lineMask = kScopeTopLevel;
        break;
      case ShaderScope::Vertex:
        lineMask = kScopeVertex;
        break;
      case ShaderScope::Fragment:
        lineMask = kScopeFragment;
        break;
      default:
        break;
    }
    if ((lineMask & scopeMask) != 0 && lines[i].find(original) != std::string::npos)
    {
      return scopes[i];
    }
  }
  return ShaderScope::Other;
}

// ---------------------------------------------------------------------------
// GLSL→MSL shim for user shader replacements.
//
// The Metal template uses the same //VTK:: marker tokens as GL, so a
// replacement written for the GLSL backend (the shared multi-backend shader
// tests) is not valid MSL verbatim. This performs a bounded, lexical
// translation of the constructs those replacements use:
//   - `out vecN X;` / `in vecN X;`  ->  `floatN X;`     (struct varyings)
//   - `vecN`/`matN` types           ->  `floatN`/`floatNxN`
//   - `normalMC` (GL model normal)  ->  `in.normal`     (vertex body)
//   - tracked varying reads/writes  ->  `in.X`/`out.X`  (fragment/vertex body)
//   - `diffuseColor` (GL fragment)  ->  `r.diffuse`     (fragment body)
// MSL-native replacements pass through untouched: every rule fires only on
// GLSL tokens and honors C-identifier word boundaries.
// ---------------------------------------------------------------------------

// Replace every word-boundary occurrence of `word` in `text` with
// `replacement`. When skipDotQualified is set, occurrences already prefixed
// with a `.` (e.g. `in.myNormal` or `out.myNormal`) are left alone so a
// Metal-native replacement is not double-qualified.
static void ReplaceWord(std::string& text, const std::string& word,
  const std::string& replacement, bool skipDotQualified)
{
  size_t pos = 0;
  while ((pos = text.find(word, pos)) != std::string::npos)
  {
    const bool boundaryBefore = (pos == 0) ||
      !(isalnum(static_cast<unsigned char>(text[pos - 1])) || text[pos - 1] == '_');
    const size_t after = pos + word.size();
    const bool boundaryAfter = (after >= text.size()) ||
      !(isalnum(static_cast<unsigned char>(text[after])) || text[after] == '_');
    const bool dotQualified = (pos > 0 && text[pos - 1] == '.');
    if (boundaryBefore && boundaryAfter && (!skipDotQualified || !dotQualified))
    {
      text.replace(pos, word.size(), replacement);
      pos += replacement.size();
    }
    else
    {
      pos += word.size();
    }
  }
}

// Scan a replacement value for GLSL varying declarations (`out vec3 NAME;`,
// `in vec4 NAME;`) and record the names. The declarations live at the
// top-level (struct) scope of the Metal template; the names are later used to
// qualify reads/writes in the vertex and fragment bodies.
static void CollectVaryingNames(const std::string& code, std::vector<std::string>& names)
{
  size_t start = 0;
  while (start <= code.size())
  {
    const size_t nl = code.find('\n', start);
    const size_t end = (nl == std::string::npos) ? code.size() : nl;
    std::string line = code.substr(start, end - start);
    start = (nl == std::string::npos) ? code.size() + 1 : nl + 1;

    const size_t b = line.find_first_not_of(" \t");
    if (b == std::string::npos)
    {
      continue;
    }
    size_t q = b;
    if (line.compare(q, 4, "out ") == 0 || line.compare(q, 3, "in ") == 0)
    {
      q = (line.compare(q, 4, "out ") == 0) ? q + 4 : q + 3;
    }
    else if (line.compare(q, 7, "varying") == 0)
    {
      q = q + 7;
      while (q < line.size() && line[q] == ' ')
      {
        ++q;
      }
    }
    else
    {
      continue;
    }

    // Expect `vec<N> NAME[;]` (GLSL only; MSL `floatN` declarations are left
    // untouched and are not tracked).
    const size_t vt = line.find("vec", q);
    if (vt == std::string::npos || vt != q || vt + 4 > line.size() ||
      !isdigit(static_cast<unsigned char>(line[vt + 3])))
    {
      continue;
    }
    const size_t nb = line.find_first_not_of(" \t", vt + 4);
    if (nb == std::string::npos)
    {
      continue;
    }
    const size_t ne = line.find_first_of(" \t[;", nb);
    if (ne == std::string::npos)
    {
      continue;
    }
    std::string name = line.substr(nb, ne - nb);
    if (!name.empty() &&
      std::find(names.begin(), names.end(), name) == names.end())
    {
      names.push_back(name);
    }
  }
}

// Apply the lexical GLSL→MSL translation to a replacement value destined for
// the given scope.
static void TranslateGlslToMsl(std::string& code, uint32_t scopeMask,
  const std::vector<std::string>& varyingNames)
{
  if (scopeMask & kScopeTopLevel)
  {
    // `out vecN X;` / `in vecN X;` -> `floatN X;`: strip the GLSL qualifier at
    // statement starts before the type rewrite below turns `vecN` into `floatN`.
    std::string out;
    out.reserve(code.size());
    size_t start = 0;
    while (start <= code.size())
    {
      const size_t nl = code.find('\n', start);
      const size_t end = (nl == std::string::npos) ? code.size() : nl;
      std::string line = code.substr(start, end - start);
      const size_t b = line.find_first_not_of(" \t");
      if (b != std::string::npos)
      {
        if (line.compare(b, 4, "out ") == 0 && line.find("vec", b + 4) == b + 4)
        {
          line.erase(b, 4);
        }
        else if (line.compare(b, 3, "in ") == 0 && line.find("vec", b + 3) == b + 3)
        {
          line.erase(b, 3);
        }
      }
      out += line;
      if (nl != std::string::npos)
      {
        out += '\n';
        start = nl + 1;
      }
      else
      {
        break;
      }
    }
    code = out;
  }

  if (scopeMask & kScopeVertex)
  {
    // GL writes the varying through the `out` instance; MSL struct members are
    // accessed via the vertex function's `VertexOut out` local.
    for (const auto& name : varyingNames)
    {
      ReplaceWord(code, name, "out." + name, /*skipDotQualified=*/true);
    }
    ReplaceWord(code, "normalMC", "in.normal", /*skipDotQualified=*/true);
  }
  else if (scopeMask & kScopeFragment)
  {
    // GL reads the varying by bare name; MSL reads the interpolated struct
    // member through the fragment function's `VertexOut in` parameter.
    for (const auto& name : varyingNames)
    {
      ReplaceWord(code, name, "in." + name, /*skipDotQualified=*/true);
    }
    ReplaceWord(code, "diffuseColor", "r.diffuse", /*skipDotQualified=*/true);
    // GL folds the diffuse intensity into the diffuse color before the lighting
    // (vec3 diffuseColor = diffuseIntensity * diffuseColorUniform), so a custom
    // `diffuseColor = X` replacement REPLACES the intensity-scaled value and the
    // final GL color uses X directly. MSL applies the intensity at the end
    // (m.diffuseColor.w * totalDiffuse), so divide X back out to reproduce GL.
    size_t assign = 0;
    static const char kDiffuseAssign[] = "r.diffuse = ";
    while ((assign = code.find(kDiffuseAssign, assign)) != std::string::npos)
    {
      const size_t rhs = assign + sizeof(kDiffuseAssign) - 1;
      const size_t semi = code.find(';', rhs);
      if (semi == std::string::npos)
      {
        break;
      }
      // Parenthesize the whole RHS so the division is not captured by the
      // lowest-precedence operator in the expression, and guard the divisor
      // against a zero diffuse intensity (final MSL multiply yields 0 then).
      const std::string expr = code.substr(rhs, semi - rhs);
      const std::string replacement = "(" + expr + ") / max(m.diffuseColor.w, 1e-6)";
      code.replace(rhs, semi - rhs, replacement);
      assign = rhs + replacement.size();
    }
  }

  // GLSL type names -> MSL equivalents (word-boundary so `myVec3` is safe).
  const std::pair<const char*, const char*> typeMap[] = {
    { "vec4", "float4" }, { "vec3", "float3" }, { "vec2", "float2" },
    { "mat4", "float4x4" }, { "mat3", "float3x3" }, { "mat2", "float2x2" },
  };
  for (const auto& tp : typeMap)
  {
    ReplaceWord(code, tp.first, tp.second, /*skipDotQualified=*/false);
  }
}

// Select the diffuse texture the mapper samples for an actor: the batch/block
// texture override, else the actor texture, else the first non-PBR named
// property texture (matching the GL mapper's routing of named 2D textures
// through the diffuse sampler). Shared by UpdateActorTexture (upload) and
// UpdateMaterialUniforms (ClampToBorder color) so both agree on the source.
static vtkTexture* SelectActorDiffuseTexture(vtkActor* actor, vtkTexture* blockTexture)
{
  vtkTexture* texture = blockTexture ? blockTexture : (actor ? actor->GetTexture() : nullptr);
  if (!texture && actor && actor->GetProperty())
  {
    const auto& propTextures = actor->GetProperty()->GetAllTextures();
    for (const auto& pt : propTextures)
    {
      if (pt.second && pt.first != "albedoTex" && pt.first != "normalTex" &&
        pt.first != "materialTex" && pt.first != "brdfTex" &&
        pt.first != "emissiveTex" && pt.first != "anisotropyTex" &&
        pt.first != "coatNormalTex" && pt.first != "colortexture")
      {
        texture = pt.second;
        break;
      }
    }
  }
  return texture;
}

// Build the MSL source compiled for a custom-shader actor: the shared template
// plus the actor's replacements applied in scope. Returns false (and leaves
// outSource untouched) when the actor has no shader replacements.
static bool BuildCustomShaderSource(vtkActor* actor, std::string& outSource)
{
  vtkShaderProperty* sp = actor ? actor->GetShaderProperty() : nullptr;
  if (!sp || sp->GetNumberOfShaderReplacements() == 0)
  {
    return false;
  }

  std::vector<std::string> lines;
  {
    std::string cur;
    for (const char* p = vtkMetalShaders; *p; ++p)
    {
      if (*p == '\n')
      {
        lines.push_back(cur);
        cur.clear();
      }
      else
      {
        cur.push_back(*p);
      }
    }
    if (!cur.empty())
    {
      lines.push_back(cur);
    }
  }
  const std::vector<ShaderScope> scopes = ComputeLineScopes(vtkMetalShaders);

  // Collect the varying names declared by the GLSL-style Dec replacements
  // first so the body replacements can qualify reads/writes correctly.
  const int count = sp->GetNumberOfShaderReplacements();
  std::vector<std::string> varyingNames;
  for (int i = 0; i < count; ++i)
  {
    std::string rname;
    bool replaceFirst = false;
    std::string replacementValue;
    bool replaceAll = false;
    sp->GetNthShaderReplacement(i, rname, replaceFirst, replacementValue, replaceAll);
    const std::string typeStr = sp->GetNthShaderReplacementTypeAsString(i);
    if (typeStr == "Vertex" || typeStr == "Fragment")
    {
      CollectVaryingNames(replacementValue, varyingNames);
    }
  }

  // GL applies the replaceFirst replacements before the template's default
  // substitutions and the rest after. The MSL template has no defaults left to
  // inject between the two, but preserve the ordering for API fidelity.
  for (int pass = 0; pass < 2; ++pass)
  {
    const bool wantFirst = (pass == 0);
    for (int i = 0; i < count; ++i)
    {
      std::string name;
      bool replaceFirst = false;
      std::string replacementValue;
      bool replaceAll = false;
      sp->GetNthShaderReplacement(i, name, replaceFirst, replacementValue, replaceAll);
      if (replaceFirst != wantFirst)
      {
        continue;
      }

      const std::string typeStr = sp->GetNthShaderReplacementTypeAsString(i);
      uint32_t scopeMask = 0;
      if (typeStr == "Vertex")
      {
        scopeMask = kScopeTopLevel | kScopeVertex;
      }
      else if (typeStr == "Fragment")
      {
        scopeMask = kScopeFragment;
      }
      else
      {
        // Geometry/tessellation replacements have no Metal surface analog.
        continue;
      }

      // Translate the value with the rules of the scope its token is actually
      // injected into (a vertex replacement like `//VTK::Normal::Impl` that
      // lands in the vertex body must not have its struct-declaration sibling
      // rewritten).
      uint32_t translateScope = 0;
      switch (FindTokenScope(lines, scopes, name, scopeMask))
      {
        case ShaderScope::TopLevel:
          translateScope = kScopeTopLevel;
          break;
        case ShaderScope::Vertex:
          translateScope = kScopeVertex;
          break;
        case ShaderScope::Fragment:
          translateScope = kScopeFragment;
          break;
        default:
          translateScope = scopeMask;
          break;
      }
      TranslateGlslToMsl(replacementValue, translateScope, varyingNames);
      ReplaceInScope(lines, scopes, name, replacementValue, replaceAll, scopeMask);
    }
  }

  outSource.clear();
  for (const auto& line : lines)
  {
    outSource += line;
    outSource += '\n';
  }
  return true;
}

// Scene-uniform flag constants (offset 256 in SceneUniformBuffer)
[[maybe_unused]] constexpr uint32_t VTK_METAL_SCENE_FLAG_PARALLEL_PROJECTION = 1u << 0;
constexpr uint32_t VTK_METAL_SCENE_FLAG_VERTEX_VISIBILITY   = 1u << 3;
constexpr uint32_t VTK_METAL_SCENE_FLAG_SPHERE_POINTS       = 1u << 5;
constexpr uint32_t VTK_METAL_SCENE_FLAG_POINT_SHAPE         = 1u << 7;
constexpr uint32_t VTK_METAL_SCENE_FLAG_HAS_SURFACE_COLORS  = 1u << 8;
constexpr uint32_t VTK_METAL_SCENE_FLAG_HAS_ACTOR_TEXTURE   = 1u << 9;
constexpr uint32_t VTK_METAL_SCENE_FLAG_HAS_SURFACE_ALPHA   = 1u << 10;
constexpr uint32_t VTK_METAL_SCENE_FLAG_HAS_CELL_TEXTURE    = 1u << 11;
constexpr uint32_t VTK_METAL_SCENE_FLAG_USE_PRIMITIVE_CELL_IDS = 1u << 12;
// Scalar-texture coloring (InterpolateScalarsBeforeMapping): the surface
// fragment resolves its color from a LUT texture via the
// interpolated scalar texture coordinate instead of per-vertex colors.
constexpr uint32_t VTK_METAL_SCENE_FLAG_HAS_SCALAR_LUT      = 1u << 13;
// 1px lines from inputs without point normals (or flat interpolation) render
// with the flat vertex color: matches vtkOpenGLPolyDataMapper's NoLighting
// decision for line primitives in GetNeedToRebuildShaders. Read only by the
// dedicated fragment_main_line entry, so surface draws never see it.
constexpr uint32_t VTK_METAL_SCENE_FLAG_LINES_UNLIT         = 1u << 14;
// The actor's input actually has point normals. When clear, the vertex-normal
// buffer holds the mapper's dummy (0,1,0) fill (the Metal vertex descriptor
// requires a slot-1 buffer), so lit line fragments must synthesize a
// camera-aligned normal from view-position derivatives like GL's
// ReplaceShaderNormal no-point-normals path. Mirrors
// VTK_METAL_SCENE_FLAG_GLYPH_HAS_NORMALS for the line entry points.
constexpr uint32_t VTK_METAL_SCENE_FLAG_LINES_HAVE_NORMALS  = 1u << 20;
// Property lighting disabled (vtkProperty::SetLighting(false)): surfaces and
// points skip the Phong loop and emit the flat ambient+diffuse color, matching
// vtkGLSLModLight's complexity-0 path (lines are already covered by
// VTK_METAL_SCENE_FLAG_LINES_UNLIT, which folds prop->GetLighting() in).
constexpr uint32_t VTK_METAL_SCENE_FLAG_LIGHTING_DISABLED   = 1u << 16;
constexpr uint32_t VTK_METAL_SCENE_FLAG_HAS_POINT_COLORS    = 1u << 17;
// RenderLinesAsTubes: wide lines build a fake cylinder normal across the width
// (lit tube look), matching GL's real tube geometry; otherwise wide lines are
// flat across the width like GL's native glLineWidth rendering. Read only by
// the thick-line/round-cap/miter-join line fragments.
constexpr uint32_t VTK_METAL_SCENE_FLAG_LINES_TUBE_SHADING  = 1u << 19;

constexpr uint32_t VTK_METAL_DYNAMIC_ACTOR_FLAG_MASK =
    VTK_METAL_SCENE_FLAG_VERTEX_VISIBILITY |
    VTK_METAL_SCENE_FLAG_SPHERE_POINTS |
    VTK_METAL_SCENE_FLAG_POINT_SHAPE |
    VTK_METAL_SCENE_FLAG_HAS_SURFACE_COLORS |
    VTK_METAL_SCENE_FLAG_HAS_ACTOR_TEXTURE |
    VTK_METAL_SCENE_FLAG_HAS_SURFACE_ALPHA |
    VTK_METAL_SCENE_FLAG_HAS_CELL_TEXTURE |
    VTK_METAL_SCENE_FLAG_USE_PRIMITIVE_CELL_IDS |
    VTK_METAL_SCENE_FLAG_HAS_SCALAR_LUT |
    VTK_METAL_SCENE_FLAG_LINES_UNLIT |
    VTK_METAL_SCENE_FLAG_LIGHTING_DISABLED |
    VTK_METAL_SCENE_FLAG_HAS_POINT_COLORS |
    VTK_METAL_SCENE_FLAG_LINES_TUBE_SHADING |
    VTK_METAL_SCENE_FLAG_LINES_HAVE_NORMALS;

id<MTLBuffer> CreateZeroBuffer(id<MTLDevice> device, size_t bytes)
{
  if (!device || bytes == 0)
  {
    return nil;
  }
  id<MTLBuffer> buffer =
      [device newBufferWithLength:bytes
                          options:MTLResourceStorageModeShared];
  if (buffer)
  {
    memset([buffer contents], 0, bytes);
  }
  return buffer;
}

// Shared GPU/CPU picking ID layout (see vtkMetalPickTypes.h). Written into
// PropIdBuffer before each draw; consumed by vertex shaders as buffer(7)/
// buffer(6)/buffer(12)/buffer(10).
using PickIds = vtkMetalPickIds;

// Cell-color texture layout: must match kCellTextureWidth in
// MetalShaders.metal. 2^13 texels per row so the fragment shader's div/mod on
// the primitive id compile to a shift and mask; 8192*16384 texels covers up
// to 134M triangles (the same cap as a desktop GL buffer texture).
constexpr NSUInteger kCellTextureWidth = 8192;

} // namespace

VTK_ABI_NAMESPACE_BEGIN

vtkStandardNewMacro(vtkMetalPolyDataMapper);

//------------------------------------------------------------------------------
vtkOverrideAttribute* vtkMetalPolyDataMapper::CreateOverrideAttributes()
{
  return vtkOverrideAttribute::CreateAttributeChain("RenderingBackend", "Metal", nullptr);
}

//------------------------------------------------------------------------------
struct vtkMetalPolyDataMapper::vtkMetalPolyDataMapperInternals
{
  // Triangle / line geometry
  id<MTLBuffer> VertexPositionBuffer = nil;
  id<MTLBuffer> VertexNormalBuffer = nil;
  id<MTLBuffer> IndexBuffer = nil;
  id<MTLBuffer> LineIndexBuffer = nil;

  // P1-1A/1B: per-vertex color for triangle/line surfaces (float4 RGBA per vertex)
  id<MTLBuffer> SurfaceColorBuffer = nil;
  bool HasSurfaceColors = false;

  // Per-cell color port (the "cell texture"): one RGBA8Unorm texel per output
  // triangle in a 2D texture, resolved in the fragment shader via
  // [[primitive_id]] — the direct analog of GL's gl_PrimitiveID + textureC
  // (a buffer texture). The texture is laid out row-major with width
  // kCellTextureWidth so the shader's div/mod are a shift and mask; fetching
  // through the texture unit avoids the per-fragment device-buffer load that a
  // float4 buffer would require. CellPrimitiveIdBuffer carries the matching
  // 1-based cell id so picking reports the exact owning cell instead of the
  // provoking vertex's first-wins value.
  id<MTLTexture> CellColorTexture = nil;
  id<MTLBuffer> CellPrimitiveIdBuffer = nil;
  vtkIdType CellColorCount = 0;
  vtkIdType CellPrimitiveIdCount = 0;

  // P5-5A: texture coordinates for triangles (float2 per vertex)
  id<MTLBuffer> TriangleUVBuffer = nil;

  // Scalar-texture coloring (InterpolateScalarsBeforeMapping): the LUT is
  // uploaded as a 2-row texture (row 0 = color ramp, row 1 =
  // NaN color) and the per-vertex scalar texture coordinates
  // (vtkMapper::ColorCoordinates, float2) live in ScalarCoordBuffer (vertex
  // buffer(12), parallel to positions). The fragment shader interpolates the
  // coordinate and samples the texture — GL's texture(colortexture, ...) path.
  id<MTLBuffer> ScalarCoordBuffer = nil;
  id<MTLTexture> ScalarLUTTexture = nil;      // fragment texture(9)
  id<MTLSamplerState> ScalarLUTSampler = nil; // nearest min/mag, clamp-to-edge, sampler(1)
  bool HasScalarLUT = false;
  id<MTLBuffer> ZeroScalarCoordBuffer = nil;

  id<MTLRenderPipelineState> TrianglePipeline = nil;
  id<MTLRenderPipelineState> LinePipeline = nil;
  // 8C: OIT accumulate variant of the 1px line pipeline (RGBA16F + R16F).
  id<MTLRenderPipelineState> LineOITPipeline = nil;

  // Surface pipeline specialization (the "GL way"): one shader source,
  // specialized per feature set at pipeline creation via function constants.
  // TriangleSurfacePipelines caches one pipeline per feature mask, so a plain
  // opaque surface (no scalar colors, no actor texture, no alpha, no backface
  // material, no single-pass edges) compiles to a lean program with no
  // vertexColor/uv/edge/ID varying traffic or fragment work — matching what
  // GL's shader-template substitution produces. The emit-IDs bit is set when a
  // hardware selector is active. Bits map 1:1 to the shader's function
  // constant indices (kHasSurfaceColors..kEmitIds in MetalShaders.metal).
  enum : uint32_t
  {
    kSurfaceFeatureColors = 1u << 0,
    kSurfaceFeatureTexture = 1u << 1,
    kSurfaceFeatureAlpha = 1u << 2,
    kSurfaceFeatureBackface = 1u << 3,
    kSurfaceFeatureEdges = 1u << 4,
    kSurfaceFeatureEmitIds = 1u << 5,
    kSurfaceFeatureCellTexture = 1u << 6,
    // Not a shader function constant: selects the depth-writing fragment entry
    // (fragment_main) vs the early-Z entry (fragment_main_nodepth) when a
    // coincident polygon offset is active.
    kSurfaceFeatureDepthOffset = 1u << 7,
    // Scalar-texture coloring: drives the kHasScalarLUT function constant
    // (index 15) so the surface pipeline samples the LUT
    // texture for its color (GL's texture(colortexture, ...) path).
    kSurfaceFeatureScalarLUT = 1u << 8,
    // Property lighting disabled (vtkProperty::SetLighting(false)): baked into
    // the kLightingDisabled function constant (index 16) so the unlit surface
    // pipeline compiles with the Phong loop removed — the GL complexity-0
    // analog (vtkGLSLModLight bakes the light complexity into the shader).
    kSurfaceFeatureLightingDisabled = 1u << 9,
  };
  uint32_t SurfaceFeatureMask = 0;
  bool SurfaceNeedsDepthWrite = false;
  // Number of enabled lights for the current frame (computed in
  // UpdateLightUniforms). Surface pipelines are additionally keyed by this
  // count so the shader's lighting loop unrolls to exactly that many lights.
  int SurfaceLightCount = 1;
  // Shader light type of the first enabled light (0 headlight, 1
  // directional/camera, 2 point, 3 spot), baked like the count so the
  // single-light surface pipelines fold the per-fragment type dispatch.
  int SurfaceLightType = 1;
  // Cache key for the per-renderer light uniforms. Lighting is a property of
  // the renderer (active camera + light collection), so every actor rendered
  // by that renderer shares the same uniforms; recompute only when one of
  // those inputs changes instead of once per actor per frame.
  vtkRenderer* LightCacheRenderer = nullptr;
  vtkCamera* LightCacheCamera = nullptr;
  vtkMTimeType LightCacheMTime = 0;
  // TriangleSurfacePipelines is keyed by the effective shader library pointer
  // (full width) plus (feature mask | light count | light type), so actors with
  // different custom shaders (different vtkShaderProperty replacements) get
  // distinct surface pipelines without truncating the 64-bit library pointer.
  // Each entry retains the library so the key address cannot be reused by a
  // different library while the pipeline is cached (e.g. after render-window
  // teardown), which would otherwise return a pipeline compiled from the wrong
  // shader source.
  struct SurfacePipelineEntry
  {
    id<MTLLibrary> Library = nil;
    id<MTLRenderPipelineState> Pipeline = nil;
    void Release()
    {
      vtkMetalMRC::ReleaseAndNil(this->Library);
      vtkMetalMRC::ReleaseAndNil(this->Pipeline);
    }
  };
  std::map<std::pair<uintptr_t, uint64_t>, SurfacePipelineEntry> TriangleSurfacePipelines;

  // Custom shader support: the shader library the specialized surface
  // pipelines are compiled from. Equals the shared library when the current
  // actor has no shader replacements, or a per-actor library built from
  // MetalShaders.metal + the actor's substitutions (cached by the render
  // window keyed on source). Raw pointer, set per-frame in RenderPiece and
  // consumed by RebuildRenderBundle in the same call; both the render window
  // and any built pipelines keep it alive.
  id<MTLLibrary> EffectiveShaderLibrary = nil;

  // P5-5A: Actor texture and sampler for texture mapping
  id<MTLTexture> ActorTexture = nil;
  id<MTLSamplerState> ActorSampler = nil;
  int ActorTextureWidth = 0;
  int ActorTextureHeight = 0;
  int CachedTextureWrap = -1;
  std::unique_ptr<unsigned char[]> TextureUploadData;
  size_t TextureUploadDataSize = 0;
  std::unique_ptr<unsigned char[]> TextureSourceSnapshot;
  size_t TextureSourceSnapshotSize = 0;
  int TextureSourceWidth = 0;
  int TextureSourceHeight = 0;
  int TextureSourceComponents = 0;
  id<MTLTexture> DefaultTexture = nil;   // 1x1 white fallback
  id<MTLSamplerState> DefaultSampler = nil;
  vtkMTimeType CachedTextureMTime = 0;
  // Per-block texture override (set by vtkMetalBatchedPolyDataMapper). Takes
  // precedence over the actor's texture in UpdateActorTexture.
  vtkSmartPointer<vtkTexture> BlockTexture;

  // Point geometry — separate buffers so points can draw independently
  id<MTLBuffer> PointPositionBuffer = nil;   // float3 per point
  id<MTLBuffer> PointNormalBuffer = nil;     // float3 per point (from data or default)
  id<MTLBuffer> PointColorBuffer = nil;      // float4 per point (RGBA, from MapScalars)
  bool HasPointColors = false;               // PointColorBuffer carries real per-point colors
  id<MTLBuffer> PointTangentBuffer = nil;    // float3 per point (from data or default)
  id<MTLBuffer> PointUVBuffer = nil;         // float2 per point (from data or default)
  id<MTLBuffer> PointColorUVBuffer = nil;    // float2 per point (from data or default)
  id<MTLBuffer> PointConnectivityBuffer = nil; // uint32 per entry (identity map)
  vtkIdType PointVertexCount = 0;             // number of points to draw
  id<MTLBuffer> VertPointConnectivityBuffer = nil; // uint32 per entry (vert-cell point ids only)
  vtkIdType VertPointVertexCount = 0;         // number of vert-cell points to draw

  id<MTLRenderPipelineState> PointPipeline = nil;       // basic 1px
  id<MTLRenderPipelineState> PointShapedPipeline = nil; // instanced quads

  // Uniforms
  id<MTLBuffer> SceneUniformBuffer = nil;
  id<MTLBuffer> MaterialUniformBuffer = nil;
  id<MTLBuffer> LightUniformBuffer = nil;
  id<MTLBuffer> CoincidentOffsetBuffer = nil;   // P1-5: polygon/line/point depth bias
  id<MTLBuffer> EdgeUniformBuffer = nil;        // per-frame single-pass edge uniforms (fragment buffer(4))
  id<MTLBuffer> VertexColorBuffer = nil;        // P1-4: vertex visibility color
  id<MTLBuffer> ClipPlaneBuffer = nil;          // P1-6: clipping planes
  // P2-8: Picking IDs
  id<MTLBuffer> TriangleCellIdBuffer = nil;    // GPU: per-triangle-vertex cell IDs
  id<MTLBuffer> LineCellIdBuffer = nil;        // GPU: per-line-index cell IDs (standard 1px lines, by vertex_id)
  id<MTLBuffer> LineSegmentCellIdBuffer = nil; // GPU: per-line-segment cell IDs (thick/round/miter lines, by instance_id)
  id<MTLBuffer> PointCellIdBuffer = nil;       // GPU: per-point cell IDs
  id<MTLBuffer> EdgeCellIdBuffer = nil;
  id<MTLBuffer> EdgeUVBuffer = nil;            // P1-2: edge overlay UV coordinates
  id<MTLBuffer> PropIdBuffer = nil;            // PickIds {propId, compositeIndex}: picking IDs

  // P2-4: separate alpha flag for opacity-only overrides
  bool HasSurfaceAlpha = false;

  // P1-3: zero fallback buffers — always provide valid bindings for shader-required slots
  id<MTLBuffer> ZeroTriangleCellIdBuffer = nil;
  id<MTLBuffer> ZeroLineCellIdBuffer = nil;
  id<MTLBuffer> ZeroEdgeCellIdBuffer = nil;
  id<MTLBuffer> ZeroTriangleUVBuffer = nil;
  id<MTLBuffer> ZeroEdgeUVBuffer = nil;
  id<MTLBuffer> ZeroCellPrimitiveIdBuffer = nil;

  vtkIdType TrianglePrimitiveCount = 0;        // number of triangles for compute dispatch
  vtkIdType LinePrimitiveCount = 0;            // number of line segments for compute dispatch

  // P6-6A: GPU tessellation — compute-based polygon → triangle / line conversion
  id<MTLComputePipelineState> PolygonToTrianglePipeline = nil;
  id<MTLComputePipelineState> PolyLineToLinePipeline = nil;
  id<MTLComputePipelineState> PolygonEdgesToLinesPipeline = nil;
  id<MTLBuffer> TessOutputConnectivityBuffer = nil; // GPU output: tessellated index buffer
  id<MTLBuffer> TessEdgeArrayBuffer = nil;          // GPU output: per-triangle edge visibility
  id<MTLBuffer> TessParamsBuffer = nil;             // uniform: numCells + cellIdOffset
  bool UseGPUTessellation = false;

  // Single-pass surface edges: per-triangle-corner boundary flags + corner positions
  id<MTLBuffer> TriangleEdgeFlagBuffer = nil;  // uint   per triangle corner (3*numTris)
  id<MTLBuffer> TrianglePosBuffer = nil;       // float3[3] corner object positions per corner record (3*numTris)
  bool SurfaceUsesIndexedEntry = false;        // pipeline-selection key: edges folded into fragment
  bool CachedSurfaceUsesIndexedEntry = false;  // indexedEntry baked into cached pipelines; rebuild on flip

  vtkIdType TriangleVertexCount = 0;
  vtkIdType TriangleIndexCount = 0;
  vtkIdType LineIndexCount = 0;
  bool HasTriangles = false;
  bool HasLines = false;
  // VTK_VERTEX / VTK_POLY_VERTEX cells present. Like GL, vertex cells are
  // drawn as points regardless of the property's representation, so the point
  // primitives must render even when representation != VTK_POINTS.
  bool HasVerts = false;

  // P2-2A: Wireframe representation — polygon edges extracted as line segments
  // When representation == VTK_WIREFRAME, polygon edges are added to LineIndexBuffer
  // and HasTriangles is set to false so only line drawing occurs.

  // P2-2B: Edge visibility on surfaces — wireframe overlay on VTK_SURFACE
  id<MTLBuffer> EdgeVertexPositionBuffer = nil; // edge vertex positions (separate from triangle positions)
  id<MTLBuffer> EdgeVertexNormalBuffer = nil;   // edge vertex normals
  id<MTLBuffer> EdgeSurfaceColorBuffer = nil;   // edge vertex colors (float4 per vertex)
  id<MTLBuffer> EdgeIndexBuffer = nil;          // polygon edge indices for wireframe overlay
  vtkIdType EdgeIndexCount = 0;
  vtkIdType EdgeVertexCount = 0;
  bool HasEdgeOverlay = false;
  id<MTLBuffer> EdgeColorUniformBuffer = nil;   // edge color (float4 RGBA)
  id<MTLRenderPipelineState> EdgePipeline = nil; // pipeline for edge rendering
  id<MTLBuffer> EdgeTubeIndexBuffer = nil;      // per-polygon closed-loop segments for mitered edge tubes
  id<MTLBuffer> EdgeTubeCellIdBuffer = nil;     // per-segment cell id for edge tube loops
  id<MTLBuffer> EdgeTubeSegmentCountBuffer = nil; // uint32: total edge tube segment count
  vtkIdType EdgeTubeSegmentCount = 0;

  // P3-3A: Thick line pipeline — screen-space quad expansion for lineWidth > 1.
  // Each tube family has a lit and an unlit (kLightingDisabled) variant — the
  // GL complexity-0 analog — selected per-actor at record time; the unlit
  // variant compiles with the Phong loop and fake-tube normal removed.
  id<MTLRenderPipelineState> ThickLinePipeline = nil;
  id<MTLRenderPipelineState> ThickLinePipelineUnlit = nil;
  id<MTLBuffer> ThickLineLineWidthBuffer = nil;  // float: line width in pixels
  vtkIdType ThickLineSegmentCount = 0;           // number of line segments for instanced draw

  // P3-3B: Round Cap + Round Join line pipeline — 36 verts per instance
  id<MTLRenderPipelineState> RoundCapLinePipeline = nil;
  id<MTLRenderPipelineState> RoundCapLinePipelineUnlit = nil;
  vtkIdType RoundCapLineSegmentCount = 0;

  // P3-3C: Miter Join line pipeline — 4 verts per instance, miter offsets in shader
  id<MTLRenderPipelineState> MiterJoinLinePipeline = nil;
  id<MTLRenderPipelineState> MiterJoinLinePipelineUnlit = nil;
  vtkIdType MiterJoinLineSegmentCount = 0;
  id<MTLBuffer> MiterJoinSegmentCountBuffer = nil;  // uint32: total segment count for bounds check

  // 8C: OIT accumulate variants of the tube line pipelines. They write
  // premultiplied color to color(0) (RGBA16F) and revealage to color(1) (R16F),
  // so translucent lines participate in the order-independent translucent pass
  // exactly like the triangle OIT pipeline. Same lit/unlit split as the
  // standard variants; OIT runs without MSAA, so no sample-count variants.
  id<MTLRenderPipelineState> ThickLineOITPipeline = nil;
  id<MTLRenderPipelineState> ThickLineOITPipelineUnlit = nil;
  id<MTLRenderPipelineState> RoundCapLineOITPipeline = nil;
  id<MTLRenderPipelineState> RoundCapLineOITPipelineUnlit = nil;
  id<MTLRenderPipelineState> MiterJoinLineOITPipeline = nil;
  id<MTLRenderPipelineState> MiterJoinLineOITPipelineUnlit = nil;

  // P2-2C: Triangle index buffers — deduplicated vertices + index buffer
  // IndexBuffer is populated when vertices can be deduplicated.

  // 8B: Depth peeling pipeline states (same vertex shader, peeling fragment shaders)
  id<MTLRenderPipelineState> TriangleInitPeelPipeline = nil;  // init depth range
  id<MTLRenderPipelineState> TrianglePeelPipeline = nil;      // main peel pass

  // 8C: Order-independent transparency accumulate pipeline. Same vertex shader,
  // fragment_main_oit outputs premultiplied color (RGBA16F) + revealage (R16F).
  id<MTLRenderPipelineState> TriangleOITPipeline = nil;

  // 8D: Vertex attribute mapping — custom per-vertex buffers from user-mapped data arrays
  std::unordered_map<std::string, id<MTLBuffer>> ExtraAttributeBuffers;
  std::unordered_map<std::string, int> ExtraAttributeComponentCounts;

  vtkMTimeType CachedInputMTime = 0;
  int CachedRepresentation = -1;
  bool CachedEdgeVisibility = false;  // P2-2B: track edge visibility changes
  float CachedLineWidth = -1.0f;     // P3-3A: track line width changes
  int CachedSampleCount = 0;        // 8A: track MSAA sample count changes
  vtkMTimeType CachedScalarMTime = 0;
  // The geometry rebuild gate keys on the actual property state that
  // BuildGeometryBuffers bakes into the color buffers (color/opacity and edge
  // color/opacity) instead of the property's MTime. That still covers a mapper
  // shared by several actors (each with its own property values) while letting
  // uniform-only property changes (lighting, ambient, diffuse, specular,
  // metallic, roughness, interpolation, ...) update without wiping the geometry.
  double CachedPropColor[3] = { -1.0, -1.0, -1.0 };
  double CachedPropEdgeColor[3] = { -1.0, -1.0, -1.0 };
  double CachedPropOpacity = -1.0;
  double CachedPropEdgeOpacity = -1.0;

  // VBO coordinate shift/scale (mirrors vtkOpenGLVertexBufferObject::UpdateShiftScale).
  // Vertex positions are baked into the float32 buffers as
  // (coord - VBOShift) * VBOScale; the inverse affine transform is folded into
  // the scene model matrix at record time so world-space positions are exact.
  // Rebuilt per-frame in RenderPiece from the mapper's shift-scale method and
  // the active camera; a change forces a geometry rebuild (the bake-in is only
  // valid while the baked values are current).
  double VBOShift[3] = { 0.0, 0.0, 0.0 };
  double VBOScale[3] = { 1.0, 1.0, 1.0 };
  bool VBOShiftScaleEnabled = false;

  // Cache key for the VBO shift/scale computation. vtkDataArray::GetRange is
  // uncached (it rescans the point array), so the AUTO methods would otherwise
  // rescans every point's range on every frame and every actor. The computed
  // shift/scale only change when the point array, the shift method, or (for the
  // camera-relative methods) the camera/actor transform changes.
  bool VBOCacheValid = false;
  vtkDataArray* VBOCachePoints = nullptr;
  vtkMTimeType VBOCachePointsMTime = 0;
  int VBOCacheMethod = -1;
  vtkMTimeType VBOCacheCameraMTime = 0;
  vtkMTimeType VBOCacheActorMTime = 0;

  // Weak reference to the owning render window (set by RenderPiece).
  // Used by Ensure* methods to access the cached shader library.
  vtkMetalRenderWindow* CachedRenderWindow = nullptr;

  // 8C: Render bundle caching — pre-recorded encoder commands for static geometry
  // When geometry hasn't changed between frames, replay cached commands instead of
  // re-encoding all setVertexBuffer/setFragmentBuffer/drawPrimitives calls.
  // This eliminates CPU encoding overhead for static scenes.
  struct RenderBundleDrawCommand
  {
    enum Type
    {
      SetPipelineState,
      SetVertexBuffer,
      SetFragmentBuffer,
      SetFragmentTexture,
      SetFragmentSamplerState,
      SetCullMode,
      DrawPrimitives,
      DrawIndexedPrimitives
    };
    Type type;

    // Polymorphic params via variant
    struct SetPipelineStateParams
    {
      id<MTLRenderPipelineState> pipeline;
    };
    struct SetBufferParams
    {
      id<MTLBuffer> buffer;
      NSUInteger offset;
      NSUInteger index;
      // When >= 0, this binding is one of the mapper's per-frame uniform
      // buffers (see UniformSlot below). The recorded buffer pointer is a
      // template; at replay time the current (renderer, actor)'s copy of that
      // slot is substituted, so a draw never reads uniforms that a later
      // renderer/actor overwrote in place while the GPU executed asynchronously.
      int uniformSlot = -1;
    };
    struct SetTextureParams
    {
      id<MTLTexture> texture;
      NSUInteger index;
    };
    struct SetSamplerParams
    {
      id<MTLSamplerState> sampler;
      NSUInteger index;
    };
    struct SetCullModeParams
    {
      MTLCullMode mode;
    };
    struct DrawPrimitivesParams
    {
      MTLPrimitiveType primitiveType;
      NSUInteger vertexStart;
      NSUInteger vertexCount;
      NSUInteger instanceCount; // 0 for non-instanced
    };
    struct DrawIndexedPrimitivesParams
    {
      MTLPrimitiveType primitiveType;
      NSUInteger indexCount;
      MTLIndexType indexType;
      id<MTLBuffer> indexBuffer;
      NSUInteger indexBufferOffset;
    };

    using Params = std::variant<SetPipelineStateParams, SetBufferParams, SetTextureParams,
      SetSamplerParams, SetCullModeParams, DrawPrimitivesParams, DrawIndexedPrimitivesParams>;
    Params params;
  };

  struct RenderBundle
  {
    std::vector<RenderBundleDrawCommand> Commands;
    bool Valid = false;

    // Precomputed uniform-bind batching tables used by ReplayRenderBundle:
    // which shader buffer indices collapse into one setVertexBuffers: /
    // setFragmentBuffers: call against the packed per-(renderer, actor) uniform
    // buffer, plus the tight contiguous range covering them. The tables depend
    // only on the recorded command list, so they are built once when the bundle
    // is recorded instead of rescanning the commands on every replay.
    struct BatchTable
    {
      static constexpr int kCount = 13; // shader buffer indices 0..12
      int VSlotAt[kCount] = {};
      int FSlotAt[kCount] = {};
      bool VBatched[kCount] = {};
      bool FBatched[kCount] = {};
      bool VConflict[kCount] = {};
      bool FConflict[kCount] = {};
      bool VNonUniform[kCount] = {};
      bool FNonUniform[kCount] = {};
      // Geometry (non-uniform) binds can join the same ranged bind as the
      // uniforms when every recorded bind at that index uses the same buffer
      // and offset. This collapses the per-draw geometry binds (position,
      // normal, color, ...) into the single setVertexBuffers:/
      // setFragmentBuffers: call, cutting the ObjC dispatch and per-buffer
      // resource-tracking cost that made Metal slower than GL's VAO path on
      // draw-call-bound scenes.
      bool VGeomBatched[kCount] = {};
      bool FGeomBatched[kCount] = {};
      bool VGeomConflict[kCount] = {};
      bool FGeomConflict[kCount] = {};
      id<MTLBuffer> VGeomBuffer[kCount] = {};
      id<MTLBuffer> FGeomBuffer[kCount] = {};
      NSUInteger VGeomOffset[kCount] = {};
      NSUInteger FGeomOffset[kCount] = {};
      int VRangeStart = 0;
      int VRangeLen = 0;
      int FRangeStart = 0;
      int FRangeLen = 0;
      bool AnyBatched = false;
    } Batch;

    void Invalidate()
    {
      Commands.clear();
      Valid = false;
    }
  };

  RenderBundle Bundle;

  // Per-(renderer, actor) uniform-buffer slots. The mapper's uniform buffers
  // (scene/camera, material, lights, ...) are single shared buffers updated in
  // place for the current renderer and actor while the mapper records its draw
  // commands. Command buffers are committed per renderer and executed by the
  // GPU asynchronously, so without per-(renderer, actor) storage every draw in
  // a multi-viewport window (or with actors sharing one mapper) would read the
  // LAST renderer's camera / LAST actor's material. Each (renderer, actor)
  // gets its own copy, written from the shared template in RenderPiece and
  // substituted at bundle-replay time.
  enum UniformSlot
  {
    kUniformScene = 0,
    kUniformMaterial = 1,
    kUniformLight = 2,
    kUniformCoincidentOffset = 3,
    kUniformEdge = 4,
    kUniformVertexColor = 5,
    kUniformClipPlane = 6,
    kUniformPropId = 7,
    kUniformEdgeColor = 8,
    kUniformThickLineWidth = 9,
    kUniformMiterJoinSegments = 10,
    kUniformEdgeTubeSegments = 11,
    kUniformSlotCount = 12
  };

  // Per-(renderer, actor) uniform storage. All twelve uniform structs are
  // packed into ONE contiguous buffer (see UniformSlotOffsets) instead of
  // twelve small buffers, so a draw can rebind them with a single batched
  // setVertexBuffers:/setFragmentBuffers: call (one resource, one render-state
  // update per stage) instead of twelve individual set*Buffer calls.
  struct PerRendererActorUniforms
  {
    // Weak identities for the (renderer, actor) pair this entry belongs to.
    // The map key is the raw pair, but a destroyed actor/renderer can be
    // replaced by a new object at the same address; comparing the weak
    // pointers detects that so the entry's buffers/caches are not reused for an
    // unrelated object.
    vtkWeakPointer<vtkRenderer> Renderer;
    vtkWeakPointer<vtkActor> Actor;
    // Multi-buffered packed uniform regions. The renderer commits command
    // buffers without waiting for GPU completion and the compositor keeps a few
    // drawables in flight, so rewriting a single StorageModeShared buffer each
    // frame can clobber uniforms a live frame is still reading. Keep up to
    // kBufferCount slots, but only rotate when the slot currently in use is
    // still referenced by an in-flight command buffer: in steady state (GPU
    // keeps up) the same slot is reused, avoiding the cache-footprint cost of
    // touching several buffers every frame. The current slot is exposed as
    // `Buffer` so the existing bind/replay paths keep working.
    static constexpr int kBufferCount = 3;
    id<MTLBuffer> Buffers[kBufferCount] = { nil, nil, nil };
    // Command buffer that last wrote each slot (retained). A slot is reusable
    // once its command buffer has completed (or errored): the GPU is no longer
    // reading its contents.
    id<MTLCommandBuffer> SlotCommandBuffer[kBufferCount] = { nil, nil, nil };
    id<MTLBuffer> Buffer = nil;
    int BufferIndex = 0;
    // Identity of the command buffer (frame) that last advanced the ring. Every
    // pass within one frame shares the renderer's command buffer, so the slot
    // is selected once per frame rather than once per pass.
    id<MTLCommandBuffer> FrameCommandBuffer = nil;

    // Cache of the per-(renderer, actor) scene-uniform model and normal
    // matrices so the double-precision matrix math in RenderPiece does not run
    // for every actor on every frame (draw-call-bound scenes pay it 1024x).
    // The model matrix depends only on the actor's model-to-world matrix and
    // the VBO shift/scale; the view-space normal matrix additionally depends
    // on the camera's view rotation. Valid only while the tracked inputs match.
    vtkMTimeType ModelMTime = 0;
    double VBOShift[3] = { 0.0, 0.0, 0.0 };
    double VBOScale[3] = { 1.0, 1.0, 1.0 };
    float ModelMat[16] = {};
    vtkMTimeType NormalMTime = 0;
    float NormalViewRot[9] = {};
    float NormalMat[9] = {};

    bool SlotFree(int idx) const
    {
      id<MTLCommandBuffer> cb = this->SlotCommandBuffer[idx];
      return cb == nil || cb.status >= MTLCommandBufferStatusCompleted;
    }

    // Select this frame's uniform slot, (re)allocate it if needed, and return
    // it to write and bind. Reuses the current slot when the frame that last
    // wrote it has completed; only rotates (round-robin to a free slot) while a
    // prior frame is still in flight.
    id<MTLBuffer> BeginFrame(id<MTLDevice> dev, NSUInteger length,
      id<MTLCommandBuffer> commandBuffer)
    {
      if (commandBuffer != this->FrameCommandBuffer)
      {
        if (!this->SlotFree(this->BufferIndex))
        {
          for (int n = 1; n < kBufferCount; ++n)
          {
            const int cand = (this->BufferIndex + n) % kBufferCount;
            if (this->SlotFree(cand))
            {
              this->BufferIndex = cand;
              break;
            }
          }
        }
        vtkMetalMRC::AssignRetained(this->FrameCommandBuffer, commandBuffer);
        vtkMetalMRC::AssignRetained(this->SlotCommandBuffer[this->BufferIndex], commandBuffer);
      }
      id<MTLBuffer>& slot = this->Buffers[this->BufferIndex];
      if (!slot)
      {
        vtkMetalMRC::AssignConsumed(slot,
          [dev newBufferWithLength:length options:MTLResourceStorageModeShared]);
      }
      this->Buffer = slot;
      return slot;
    }

    void Release()
    {
      for (auto& b : this->Buffers)
      {
        vtkMetalMRC::ReleaseAndNil(b);
      }
      for (auto& cb : this->SlotCommandBuffer)
      {
        vtkMetalMRC::ReleaseAndNil(cb);
      }
      this->Buffer = nil;
      vtkMetalMRC::ReleaseAndNil(this->FrameCommandBuffer);
    }

    // Drop all GPU state and cached matrices; used when the entry's raw key is
    // reused by a different (renderer, actor) object.
    void Reset()
    {
      this->Release();
      this->ModelMTime = 0;
      this->NormalMTime = 0;
      this->Renderer = nullptr;
      this->Actor = nullptr;
    }
  };

  std::map<std::pair<vtkRenderer*, vtkActor*>, PerRendererActorUniforms>
    RendererActorUniforms;

  // Packed-uniform-buffer layout: slot i occupies
  // [UniformSlotOffsets[i], UniformSlotOffsets[i] + 16-byte-aligned size).
  // Offsets are 16-byte aligned so they are valid set*Buffer offsets. Built
  // once from the shared template buffer lengths (every buffer exists by the
  // time the first RenderPiece uniform write runs).
  NSUInteger UniformSlotOffsets[kUniformSlotCount] = {};
  NSUInteger UniformRegionBytes = 0;
  bool UniformLayoutBuilt = false;

  void BuildUniformLayout()
  {
    if (this->UniformLayoutBuilt)
    {
      return;
    }
    id<MTLBuffer> shared[kUniformSlotCount] = {
      this->SceneUniformBuffer, this->MaterialUniformBuffer, this->LightUniformBuffer,
      this->CoincidentOffsetBuffer, this->EdgeUniformBuffer, this->VertexColorBuffer,
      this->ClipPlaneBuffer, this->PropIdBuffer, this->EdgeColorUniformBuffer,
      this->ThickLineLineWidthBuffer, this->MiterJoinSegmentCountBuffer,
      this->EdgeTubeSegmentCountBuffer
    };
    // Fallback sizes for the rarely-nil slots at layout time (edge color).
    constexpr NSUInteger kDefaultSlotSizes[kUniformSlotCount] = {
      272, 176, 528, 32, 32, 16, 112, 16, 16, 16, 16, 16
    };
    NSUInteger off = 0;
    // Metal's minimum constant-buffer offset alignment is 4 B on Apple GPUs but
    // 32 B on Mac2 (Intel/AMD) and 256 B on the iOS Simulator; align to 256 B as
    // a safe superset for every device family.
    constexpr NSUInteger kUniformSlotAlignment = 256;
    for (int i = 0; i < kUniformSlotCount; ++i)
    {
      this->UniformSlotOffsets[i] = off;
      NSUInteger len = shared[i] ? (NSUInteger)[shared[i] length] : kDefaultSlotSizes[i];
      off += (len + (kUniformSlotAlignment - 1u)) & ~(kUniformSlotAlignment - 1u);
    }
    this->UniformRegionBytes = off;
    this->UniformLayoutBuilt = true;
  }

  PerRendererActorUniforms* GetRendererActorUniforms(vtkRenderer* ren, vtkActor* act)
  {
    if (!ren || !act)
    {
      return nullptr;
    }
    const auto key = std::make_pair(ren, act);
    auto it = this->RendererActorUniforms.find(key);
    if (it != this->RendererActorUniforms.end())
    {
      // Pointer reuse guard: if this key now refers to different objects, drop
      // the previous owner's GPU buffers/caches before reusing the entry.
      if (it->second.Renderer.GetPointer() != ren || it->second.Actor.GetPointer() != act)
      {
        it->second.Reset();
        it->second.Renderer = ren;
        it->second.Actor = act;
      }
      return &it->second;
    }
    // New (renderer, actor) pair: reclaim entries whose objects have been
    // destroyed. This runs only on insertion (not per frame), so the cost is
    // amortized over actor creation.
    this->PruneDeadRendererActorUniforms();
    auto& entry = this->RendererActorUniforms[key];
    entry.Renderer = ren;
    entry.Actor = act;
    return &entry;
  }

  PerRendererActorUniforms* FindRendererActorUniforms(vtkRenderer* ren, vtkActor* act)
  {
    if (!ren || !act)
    {
      return nullptr;
    }
    auto it = this->RendererActorUniforms.find(std::make_pair(ren, act));
    if (it == this->RendererActorUniforms.end())
    {
      return nullptr;
    }
    if (it->second.Renderer.GetPointer() != ren || it->second.Actor.GetPointer() != act)
    {
      return nullptr;
    }
    return &it->second;
  }

  void PruneDeadRendererActorUniforms()
  {
    for (auto it = this->RendererActorUniforms.begin();
         it != this->RendererActorUniforms.end();)
    {
      if (!it->second.Renderer.GetPointer() || !it->second.Actor.GetPointer())
      {
        it->second.Release();
        it = this->RendererActorUniforms.erase(it);
      }
      else
      {
        ++it;
      }
    }
  }

  // Bundle validity tracking — detects when the bundle needs rebuilding.
  // Bundle is valid only when ALL of these match the values at bundle creation time.
  vtkMTimeType BundleGeometryMTime = 0;
  int BundleRepresentation = -1;
  bool BundleEdgeVisibility = false;
  float BundleLineWidth = -1.0f;
  int BundleSampleCount = 0;
  int BundlePeelMode = 0;
  bool BundleOITActive = false;
  vtkMTimeType BundleTextureMTime = 0;
  bool BundleHasActorTexture = false;
  bool BundleSelectorActive = false;
  // Point-selection pass (vtkHardwareSelector with FIELD_ASSOCIATION_POINTS):
  // the bundle records the point-sprite draw instead of the surface geometry,
  // so it must be rebuilt when the pass type flips.
  bool BundleSelectingPoints = false;

  bool BundleVertexVisibility = false;
  float BundlePointSize = -1.0f;
  bool BundleRenderPointsAsSpheres = false;
  int BundlePoint2DShape = -1;

  int BundleLineJoin = -1;

  bool BundleBackfaceCulling = false;
  bool BundleFrontfaceCulling = false;
  // Property lighting flag (vtkProperty::GetLighting): the tube-line family and
  // the surface pipelines are specialized per lighting state (GL rebuilds
  // shaders when the property lighting flag changes), so the bundle must be
  // rebuilt when this flips.
  bool BundleLighting = false;

  // Surface specialization key: the feature mask (includes the coincident
  // depth-offset bit), the baked light count/type, and the effective shader
  // library pointer all select the specialized surface pipeline at rebuild
  // time. None of them bump the mapper/actor MTime, so the bundle validity
  // check must compare them directly to avoid replaying a stale pipeline.
  uint32_t BundleSurfaceFeatureMask = 0;
  int BundleSurfaceLightCount = -1;
  int BundleSurfaceLightType = -1;
  id<MTLLibrary> BundleEffectiveShaderLibrary = nil;
  // vtkShaderProperty is not part of vtkActor::GetMTime, so track it directly.
  vtkMTimeType BundleShaderPropertyMTime = 0;

  vtkMTimeType BundleExtraAttributesMTime = 0;

  vtkMTimeType CachedExtraAttributesMTime = 0;

  // Override prop ID state (set by batched mapper for per-block picking)
  bool HasOverridePropId = false;
  uint32_t OverridePropId = 0;

  // Override composite index state (set by batched mapper for per-block picking)
  bool HasOverrideCompositeIndex = false;
  uint32_t OverrideCompositeIndex = 0;

  // Batch visual override state (set by batched mapper)
  bool UseBatchColor = false;
  double BatchColor[3] = { 1.0, 1.0, 1.0 };
  bool UseBatchOpacity = false;
  double BatchOpacity = 1.0;
  vtkMTimeType BatchOverrideMTime = 0;
  vtkMTimeType CachedBatchOverrideMTime = 0;
  vtkMTimeType BundleBatchOverrideMTime = 0;

  id<MTLCommandQueue> ComputeQueue = nil;

  id<MTLCommandQueue> EnsureComputeQueue(id<MTLDevice> device)
  {
    if (!this->ComputeQueue)
    {
      id<MTLCommandQueue> queue = [device newCommandQueue];
      vtkMetalMRC::AssignConsumed(this->ComputeQueue, queue);
    }
    return this->ComputeQueue;
  }

  void ReleasePipelines()
  {
    InvalidateRenderBundle();
    vtkMetalMRC::ReleaseAndNil(TrianglePipeline);
    vtkMetalMRC::ReleaseAndNil(LinePipeline);
    vtkMetalMRC::ReleaseAndNil(LineOITPipeline);
    for (auto& entry : TriangleSurfacePipelines)
    {
      entry.second.Release();
    }
    TriangleSurfacePipelines.clear();
    vtkMetalMRC::ReleaseAndNil(PointPipeline);
    vtkMetalMRC::ReleaseAndNil(PointShapedPipeline);
    vtkMetalMRC::ReleaseAndNil(EdgePipeline);
    vtkMetalMRC::ReleaseAndNil(ThickLinePipeline);
    vtkMetalMRC::ReleaseAndNil(ThickLinePipelineUnlit);
    vtkMetalMRC::ReleaseAndNil(RoundCapLinePipeline);
    vtkMetalMRC::ReleaseAndNil(RoundCapLinePipelineUnlit);
    vtkMetalMRC::ReleaseAndNil(MiterJoinLinePipeline);
    vtkMetalMRC::ReleaseAndNil(MiterJoinLinePipelineUnlit);
    vtkMetalMRC::ReleaseAndNil(ThickLineOITPipeline);
    vtkMetalMRC::ReleaseAndNil(ThickLineOITPipelineUnlit);
    vtkMetalMRC::ReleaseAndNil(RoundCapLineOITPipeline);
    vtkMetalMRC::ReleaseAndNil(RoundCapLineOITPipelineUnlit);
    vtkMetalMRC::ReleaseAndNil(MiterJoinLineOITPipeline);
    vtkMetalMRC::ReleaseAndNil(MiterJoinLineOITPipelineUnlit);
    vtkMetalMRC::ReleaseAndNil(TriangleInitPeelPipeline);
    vtkMetalMRC::ReleaseAndNil(TrianglePeelPipeline);
    vtkMetalMRC::ReleaseAndNil(TriangleOITPipeline);

    vtkMetalMRC::ReleaseAndNil(PolygonToTrianglePipeline);
    vtkMetalMRC::ReleaseAndNil(PolyLineToLinePipeline);
    vtkMetalMRC::ReleaseAndNil(PolygonEdgesToLinesPipeline);

    // The effective shader library pointer is transient (the render window owns
    // the libraries); just forget it so a later frame re-resolves it.
    EffectiveShaderLibrary = nil;
  }

  void InvalidateRenderBundle()
  {
    Bundle.Invalidate();
  }

  void ReleaseBuffers()
  {
    InvalidateRenderBundle();

    vtkMetalMRC::ReleaseAndNil(VertexPositionBuffer);
    vtkMetalMRC::ReleaseAndNil(VertexNormalBuffer);
    vtkMetalMRC::ReleaseAndNil(IndexBuffer);
    vtkMetalMRC::ReleaseAndNil(LineIndexBuffer);
    vtkMetalMRC::ReleaseAndNil(SurfaceColorBuffer);
    HasSurfaceColors = false;
    HasSurfaceAlpha = false;
    vtkMetalMRC::ReleaseAndNil(CellColorTexture);
    vtkMetalMRC::ReleaseAndNil(CellPrimitiveIdBuffer);
    CellColorCount = 0;
    CellPrimitiveIdCount = 0;
    SurfaceFeatureMask = 0;
    vtkMetalMRC::ReleaseAndNil(TriangleUVBuffer);
    vtkMetalMRC::ReleaseAndNil(ScalarCoordBuffer);
    vtkMetalMRC::ReleaseAndNil(ScalarLUTTexture);
    vtkMetalMRC::ReleaseAndNil(ScalarLUTSampler);
    HasScalarLUT = false;
    vtkMetalMRC::ReleaseAndNil(ZeroScalarCoordBuffer);

    vtkMetalMRC::ReleaseAndNil(ActorTexture);
    vtkMetalMRC::ReleaseAndNil(ActorSampler);
    ActorTextureWidth = 0;
    ActorTextureHeight = 0;
    CachedTextureWrap = -1;
    TextureUploadData.reset();
    TextureUploadDataSize = 0;
    TextureSourceSnapshot.reset();
    TextureSourceSnapshotSize = 0;
    TextureSourceWidth = 0;
    TextureSourceHeight = 0;
    TextureSourceComponents = 0;
    vtkMetalMRC::ReleaseAndNil(DefaultTexture);
    vtkMetalMRC::ReleaseAndNil(DefaultSampler);
    CachedTextureMTime = 0;

    vtkMetalMRC::ReleaseAndNil(EdgeVertexPositionBuffer);
    vtkMetalMRC::ReleaseAndNil(EdgeVertexNormalBuffer);
    vtkMetalMRC::ReleaseAndNil(EdgeSurfaceColorBuffer);
    vtkMetalMRC::ReleaseAndNil(EdgeIndexBuffer);
    vtkMetalMRC::ReleaseAndNil(EdgeColorUniformBuffer);
    vtkMetalMRC::ReleaseAndNil(EdgeTubeIndexBuffer);
    vtkMetalMRC::ReleaseAndNil(EdgeTubeCellIdBuffer);
    vtkMetalMRC::ReleaseAndNil(EdgeTubeSegmentCountBuffer);
    EdgeTubeSegmentCount = 0;
    EdgeIndexCount = 0;
    EdgeVertexCount = 0;
    HasEdgeOverlay = false;

    vtkMetalMRC::ReleaseAndNil(ThickLineLineWidthBuffer);
    ThickLineSegmentCount = 0;
    vtkMetalMRC::ReleaseAndNil(MiterJoinSegmentCountBuffer);
    RoundCapLineSegmentCount = 0;
    MiterJoinLineSegmentCount = 0;

    vtkMetalMRC::ReleaseAndNil(PointPositionBuffer);
    vtkMetalMRC::ReleaseAndNil(PointNormalBuffer);
    vtkMetalMRC::ReleaseAndNil(PointColorBuffer);
    HasPointColors = false;
    vtkMetalMRC::ReleaseAndNil(PointTangentBuffer);
    vtkMetalMRC::ReleaseAndNil(PointUVBuffer);
    vtkMetalMRC::ReleaseAndNil(PointColorUVBuffer);
    vtkMetalMRC::ReleaseAndNil(PointConnectivityBuffer);
    PointVertexCount = 0;
    vtkMetalMRC::ReleaseAndNil(VertPointConnectivityBuffer);
    VertPointVertexCount = 0;

    vtkMetalMRC::ReleaseAndNil(SceneUniformBuffer);
    vtkMetalMRC::ReleaseAndNil(MaterialUniformBuffer);
    vtkMetalMRC::ReleaseAndNil(LightUniformBuffer);
    LightCacheRenderer = nullptr;
    LightCacheCamera = nullptr;
    LightCacheMTime = 0;
    vtkMetalMRC::ReleaseAndNil(CoincidentOffsetBuffer);
    vtkMetalMRC::ReleaseAndNil(EdgeUniformBuffer);
    vtkMetalMRC::ReleaseAndNil(VertexColorBuffer);
    vtkMetalMRC::ReleaseAndNil(ClipPlaneBuffer);

    vtkMetalMRC::ReleaseAndNil(TriangleCellIdBuffer);
    vtkMetalMRC::ReleaseAndNil(LineCellIdBuffer);
    vtkMetalMRC::ReleaseAndNil(LineSegmentCellIdBuffer);
    vtkMetalMRC::ReleaseAndNil(PointCellIdBuffer);
    vtkMetalMRC::ReleaseAndNil(EdgeCellIdBuffer);
    vtkMetalMRC::ReleaseAndNil(EdgeUVBuffer);
    vtkMetalMRC::ReleaseAndNil(PropIdBuffer);

    vtkMetalMRC::ReleaseAndNil(ZeroTriangleCellIdBuffer);
    vtkMetalMRC::ReleaseAndNil(ZeroLineCellIdBuffer);
    vtkMetalMRC::ReleaseAndNil(ZeroEdgeCellIdBuffer);
    vtkMetalMRC::ReleaseAndNil(ZeroTriangleUVBuffer);
    vtkMetalMRC::ReleaseAndNil(ZeroEdgeUVBuffer);
    vtkMetalMRC::ReleaseAndNil(ZeroCellPrimitiveIdBuffer);

    for (auto& kv : RendererActorUniforms)
    {
      kv.second.Release();
    }
    RendererActorUniforms.clear();

    HasSurfaceAlpha = false;

    TrianglePrimitiveCount = 0;
    LinePrimitiveCount = 0;

    vtkMetalMRC::ReleaseAndNil(TessOutputConnectivityBuffer);
    vtkMetalMRC::ReleaseAndNil(TessEdgeArrayBuffer);
    vtkMetalMRC::ReleaseAndNil(TessParamsBuffer);
    vtkMetalMRC::ReleaseAndNil(TriangleEdgeFlagBuffer);
    vtkMetalMRC::ReleaseAndNil(TrianglePosBuffer);
    SurfaceUsesIndexedEntry = false;
    CachedSurfaceUsesIndexedEntry = false;
    UseGPUTessellation = false;

    TriangleVertexCount = 0;
    TriangleIndexCount = 0;
    LineIndexCount = 0;
    HasTriangles = false;
    HasLines = false;
    HasVerts = false;
    CachedInputMTime = 0;
    CachedRepresentation = -1;
    CachedEdgeVisibility = false;
    CachedLineWidth = -1.0f;
    CachedPropColor[0] = CachedPropColor[1] = CachedPropColor[2] = -1.0;
    CachedPropEdgeColor[0] = CachedPropEdgeColor[1] = CachedPropEdgeColor[2] = -1.0;
    CachedPropOpacity = -1.0;
    CachedPropEdgeOpacity = -1.0;

    for (auto& kv : ExtraAttributeBuffers)
    {
      [kv.second release];
    }
    ExtraAttributeBuffers.clear();
    ExtraAttributeComponentCounts.clear();

    // Pipelines are intentionally NOT released here: they are keyed by the
    // surface feature mask, light count/type, shader library, and sample count
    // (the specialized surface map), or hold the full-feature base pipelines
    // whose descriptors are fixed, so they never depend on the geometry
    // content. Releasing them on every input MTime change (e.g. a mapper whose
    // polydata is Modified() each frame) recompiles shaders every frame.
    // vtkMetalPolyDataMapper::ReleaseGraphicsResources / the internals
    // destructor release them once, and a sample-count change does so at the
    // RenderPiece entry.

    vtkMetalMRC::ReleaseAndNil(ComputeQueue);

    BundleGeometryMTime = 0;
    BundleRepresentation = -1;
    BundleEdgeVisibility = false;
    BundleLineWidth = -1.0f;
    BundleSampleCount = 0;
    BundlePeelMode = 0;
    BundleTextureMTime = 0;
    BundleHasActorTexture = false;
    BundleSelectorActive = false;
    BundleVertexVisibility = false;
    BundlePointSize = -1.0f;
    BundleRenderPointsAsSpheres = false;
    BundlePoint2DShape = -1;
    BundleLineJoin = -1;
    BundleBackfaceCulling = false;
    BundleFrontfaceCulling = false;
    BundleExtraAttributesMTime = 0;

    CachedExtraAttributesMTime = 0;
    CachedBatchOverrideMTime = 0;
    BundleBatchOverrideMTime = 0;
    BundleSurfaceFeatureMask = 0;
    BundleSurfaceLightCount = -1;
    BundleSurfaceLightType = -1;
    BundleEffectiveShaderLibrary = nil;
    BundleShaderPropertyMTime = 0;
    CachedScalarMTime = 0;
  }

  ~vtkMetalPolyDataMapperInternals()
  {
    ReleasePipelines();
    ReleaseBuffers();
  }
};

//------------------------------------------------------------------------------
vtkMetalPolyDataMapper::vtkMetalPolyDataMapper()
  : Internals(new vtkMetalPolyDataMapperInternals)
{
}

vtkMetalPolyDataMapper::~vtkMetalPolyDataMapper() = default;

void vtkMetalPolyDataMapper::PrintSelf(ostream& os, vtkIndent indent)
{
  this->Superclass::PrintSelf(os, indent);
}

vtkMetalPolyDataMapper::MapperHashType vtkMetalPolyDataMapper::GenerateHash(vtkPolyData* polydata)
{
  if (!polydata)
  {
    return 0;
  }
  return static_cast<MapperHashType>(polydata->GetMTime());
}

void vtkMetalPolyDataMapper::SetVBOShiftScaleMethod(int method)
{
  if (this->ShiftScaleMethod == method)
  {
    return;
  }
  this->ShiftScaleMethod = method;
  this->Modified();
}

//------------------------------------------------------------------------------
// vtkPolyDataMapper::GetBounds() runs UpdateInformation() + UpdatePiece() on
// every call, and the culler calls it for every actor every frame. That
// pipeline traversal dominates CPU time on draw-call-bound scenes. Cache the
// bounds and skip the update when the input data object, the upstream pipeline
// MTime, and the piece/ghost request are all unchanged since the last compute.
double* vtkMetalPolyDataMapper::GetBounds()
{
  const int piece = this->NumberOfSubPieces * this->Piece;
  const int numPieces = this->NumberOfSubPieces * this->NumberOfPieces;

  // Hot path: the mapper was not modified (so the cached producer/executive
  // pointers are still current) and nothing that affects the bounds changed
  // since the last compute. Use the cached producer/executive to skip the
  // GetInputAlgorithm()/SafeDownCast() executive lookups, but still re-read the
  // input through the executive for pointer identity — a producer may replace
  // its output data object without bumping the mapper's MTime, and the cached
  // pointer may already have been released, so it must never be dereferenced.
  if (this->BoundsCacheValid && !this->Static &&
    this->GetMTime() == this->BoundsCacheMapperMTime &&
    this->GetExecutive() == this->BoundsCacheExecutive && this->BoundsCacheAlgorithm &&
    this->BoundsCacheExecutive)
  {
    vtkMTimeType pipelineMTime;
    if (this->BoundsCacheSourceLike)
    {
      pipelineMTime = this->BoundsCacheAlgorithm->GetMTime();
    }
    else
    {
      this->BoundsCacheExecutive->UpdatePipelineMTime();
      pipelineMTime = this->BoundsCacheExecutive->GetPipelineMTime();
    }
    vtkPolyData* input = this->GetInput();
    const vtkMTimeType inputMTime = input ? input->GetMTime() : 0;
    if (input == this->BoundsCacheInput && inputMTime == this->BoundsCacheInputMTime &&
      pipelineMTime == this->BoundsCachePipelineMTime && piece == this->BoundsCachePiece &&
      numPieces == this->BoundsCacheNumPieces &&
      this->GhostLevel == this->BoundsCacheGhostLevel)
    {
      return this->Bounds;
    }
  }

  vtkAlgorithm* alg = this->GetInputAlgorithm();
  vtkDemandDrivenPipeline* exec =
    vtkDemandDrivenPipeline::SafeDownCast(this->GetExecutive());
  // No pipeline (e.g. SetInputData), static mapper, or non-demand-driven
  // executive: defer to the base implementation.
  if (this->Static || !alg || !exec)
  {
    this->BoundsCacheValid = false;
    return this->Superclass::GetBounds();
  }

  // A source-like producer (no input ports) has no upstream pipeline to walk,
  // so its own MTime is the complete pipeline MTime; deep pipelines still need
  // the executive's (metadata-only) recursive ComputePipelineMTime traversal.
  const bool sourceLike = (alg->GetNumberOfInputPorts() == 0);

  double* bounds = this->Superclass::GetBounds();

  // Re-read after the update: UpdatePiece() may execute the pipeline and
  // replace the input data object.
  vtkPolyData* input = this->GetInput();
  vtkMTimeType postPipelineMTime;
  if (sourceLike)
  {
    postPipelineMTime = alg->GetMTime();
  }
  else
  {
    exec->UpdatePipelineMTime();
    postPipelineMTime = exec->GetPipelineMTime();
  }
  this->BoundsCacheInput = input;
  this->BoundsCacheAlgorithm = alg;
  this->BoundsCacheExecutive = exec;
  this->BoundsCacheSourceLike = sourceLike;
  this->BoundsCacheMapperMTime = this->GetMTime();
  this->BoundsCacheInputMTime = input ? input->GetMTime() : 0;
  this->BoundsCachePipelineMTime = postPipelineMTime;
  this->BoundsCachePiece = piece;
  this->BoundsCacheNumPieces = numPieces;
  this->BoundsCacheGhostLevel = this->GhostLevel;
  this->BoundsCacheValid = true;
  return bounds;
}

void vtkMetalPolyDataMapper::ReleaseGraphicsResources(vtkWindow* w)
{
  this->Internals->ReleasePipelines();
  this->Internals->ReleaseBuffers();
  this->Superclass::ReleaseGraphicsResources(w);
}

//------------------------------------------------------------------------------
// 8D: Vertex attribute mapping — map VTK data arrays to generic vertex attributes.
// Follows the same pattern as vtkOpenGLPolyDataMapper: stores mappings and creates
// per-point GPU buffers that are bound at buffer indices 16+ for custom shaders.
//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::MapDataArrayToVertexAttribute(
  const char* vertexAttributeName,
  const char* dataArrayName,
  int fieldAssociation,
  int componentno)
{
  if (!vertexAttributeName)
  {
    return;
  }

  // Remove existing mapping for this attribute name
  this->RemoveVertexAttributeMapping(vertexAttributeName);
  if (!dataArrayName)
  {
    return;
  }

  ExtraAttributeValue aval;
  aval.DataArrayName = dataArrayName;
  aval.FieldAssociation = fieldAssociation;
  aval.ComponentNumber = componentno;

  this->ExtraAttributes.insert(std::make_pair(vertexAttributeName, aval));

  this->Internals->InvalidateRenderBundle();
  this->Modified();
  this->ExtraAttributesMTime.Modified();
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::RemoveVertexAttributeMapping(const char* vertexAttributeName)
{
  if (!vertexAttributeName)
  {
    return;
  }
  auto itr = this->ExtraAttributes.find(vertexAttributeName);
  if (itr != this->ExtraAttributes.end())
  {
    this->ExtraAttributes.erase(itr);
    this->Internals->InvalidateRenderBundle();
    this->Modified();
    this->ExtraAttributesMTime.Modified();
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::RemoveAllVertexAttributeMappings()
{
  if (this->ExtraAttributes.empty())
  {
    return;
  }
  this->ExtraAttributes.clear();
  this->Internals->InvalidateRenderBundle();
  this->Modified();
  this->ExtraAttributesMTime.Modified();
}

//------------------------------------------------------------------------------
// 8C: Render bundle — replay cached encoder commands on the current render encoder.
// Uniform buffers (scene, material, light, etc.) are updated in-place each frame,
// so replaying the same buffer bindings reads the latest content automatically.
// Buffer bindings tagged with a UniformSlot are swapped for the current
// (renderer, actor)'s packed uniform buffer: the recorded pointer is only a
// template, because the shared buffers are overwritten by each renderer/actor
// while the GPU executes the previously committed command buffers asynchronously.
void vtkMetalPolyDataMapper::ReplayRenderBundle(
  void* mtlEncoder, vtkRenderer* ren, vtkActor* act)
{
  id<MTLRenderCommandEncoder> encoder = (id<MTLRenderCommandEncoder>)mtlEncoder;
  using Cmd = vtkMetalPolyDataMapperInternals::RenderBundleDrawCommand;
  auto* uniforms = this->Internals->FindRendererActorUniforms(ren, act);
  id<MTLBuffer> packed = (uniforms && uniforms->Buffer) ? uniforms->Buffer : nil;

  // Batch the recorded buffer binds into one setVertexBuffers: and one
  // setFragmentBuffers: call, so each draw rebinds everything with a single
  // render-state update per stage instead of up to twelve individual
  // set*Buffer dispatches. The batching tables were computed when the bundle
  // was recorded (see RebuildRenderBundle). Uniform binds are substituted for
  // the current (renderer, actor)'s packed buffer; geometry binds are included
  // when every recorded bind at that index used the same buffer and offset.
  // Conflicting indices stay as in-order individual binds.
  const auto& batch = this->Internals->Bundle.Batch;
  if (packed && batch.AnyBatched)
  {
    if (batch.VRangeLen > 0)
    {
      id<MTLBuffer> vBufs[vtkMetalPolyDataMapperInternals::RenderBundle::BatchTable::kCount];
      NSUInteger vOffs[vtkMetalPolyDataMapperInternals::RenderBundle::BatchTable::kCount];
      for (int i = 0; i < batch.VRangeLen; ++i)
      {
        const int idx = batch.VRangeStart + i;
        const bool vUniform =
          batch.VBatched[idx] && !batch.VConflict[idx] && !batch.VNonUniform[idx];
        const bool vGeom = batch.VGeomBatched[idx] && !batch.VGeomConflict[idx];
        if (vUniform)
        {
          vBufs[i] = packed;
          vOffs[i] = this->Internals->UniformSlotOffsets[batch.VSlotAt[idx]];
        }
        else if (vGeom)
        {
          vBufs[i] = batch.VGeomBuffer[idx];
          vOffs[i] = batch.VGeomOffset[idx];
        }
        else
        {
          vBufs[i] = nil;
          vOffs[i] = 0;
        }
      }
      [encoder setVertexBuffers:vBufs offsets:vOffs
        withRange:NSMakeRange((NSUInteger)batch.VRangeStart, (NSUInteger)batch.VRangeLen)];
    }
    if (batch.FRangeLen > 0)
    {
      id<MTLBuffer> fBufs[vtkMetalPolyDataMapperInternals::RenderBundle::BatchTable::kCount];
      NSUInteger fOffs[vtkMetalPolyDataMapperInternals::RenderBundle::BatchTable::kCount];
      for (int i = 0; i < batch.FRangeLen; ++i)
      {
        const int idx = batch.FRangeStart + i;
        const bool fUniform =
          batch.FBatched[idx] && !batch.FConflict[idx] && !batch.FNonUniform[idx];
        const bool fGeom = batch.FGeomBatched[idx] && !batch.FGeomConflict[idx];
        if (fUniform)
        {
          fBufs[i] = packed;
          fOffs[i] = this->Internals->UniformSlotOffsets[batch.FSlotAt[idx]];
        }
        else if (fGeom)
        {
          fBufs[i] = batch.FGeomBuffer[idx];
          fOffs[i] = batch.FGeomOffset[idx];
        }
        else
        {
          fBufs[i] = nil;
          fOffs[i] = 0;
        }
      }
      [encoder setFragmentBuffers:fBufs offsets:fOffs
        withRange:NSMakeRange((NSUInteger)batch.FRangeStart, (NSUInteger)batch.FRangeLen)];
    }
  }

  for (const auto& cmd : this->Internals->Bundle.Commands)
  {
    switch (cmd.type)
    {
      case Cmd::SetPipelineState:
        [encoder setRenderPipelineState:std::get<Cmd::SetPipelineStateParams>(cmd.params).pipeline];
        break;
      case Cmd::SetVertexBuffer:
      {
        const auto& p = std::get<Cmd::SetBufferParams>(cmd.params);
        // Skip binds already covered by the batched setVertexBuffers call (the
        // batch bound the packed uniform buffer and any uniform geometry
        // buffers for the whole draw, so the per-command bind is redundant).
        constexpr int kShaderBufferCount = 13; // shader buffer indices 0..12
        if (packed && p.uniformSlot >= 0 && p.index < kShaderBufferCount &&
          batch.VBatched[p.index] && !batch.VConflict[p.index] && !batch.VNonUniform[p.index] &&
          batch.VSlotAt[p.index] == p.uniformSlot)
        {
          break;
        }
        if (packed && p.uniformSlot < 0 && p.index < kShaderBufferCount &&
          batch.VGeomBatched[p.index] && !batch.VGeomConflict[p.index] &&
          batch.VGeomBuffer[p.index] == p.buffer && batch.VGeomOffset[p.index] == p.offset)
        {
          break;
        }
        id<MTLBuffer> buffer = p.buffer;
        if (p.uniformSlot >= 0 && uniforms && uniforms->Buffer)
        {
          buffer = uniforms->Buffer;
          [encoder setVertexBuffer:buffer
                            offset:this->Internals->UniformSlotOffsets[p.uniformSlot]
                           atIndex:p.index];
          break;
        }
        [encoder setVertexBuffer:buffer offset:p.offset atIndex:p.index];
        break;
      }
      case Cmd::SetFragmentBuffer:
      {
        const auto& p = std::get<Cmd::SetBufferParams>(cmd.params);
        if (DebugEdgeEnabled() && p.index == 4 &&
          p.uniformSlot == this->Internals->kUniformEdge && packed)
        {
          float* fb = reinterpret_cast<float*>(
            static_cast<char*>([packed contents]) +
            this->Internals->UniformSlotOffsets[p.uniformSlot]);
          fprintf(stderr, "[DBG] Replay setFragmentBuffer(4) act=%p slot=%d data=(%f,%f,%f,%f)\n",
            (void*)act, p.uniformSlot, fb[0], fb[1], fb[2], fb[3]);
        }
        // Skip uniform binds already covered by the batched setFragmentBuffers call.
        constexpr int kShaderBufferCount = 13; // shader buffer indices 0..12
        if (packed && p.uniformSlot >= 0 && p.index < kShaderBufferCount &&
          batch.FBatched[p.index] && !batch.FConflict[p.index] && !batch.FNonUniform[p.index] &&
          batch.FSlotAt[p.index] == p.uniformSlot)
        {
          break;
        }
        if (packed && p.uniformSlot < 0 && p.index < kShaderBufferCount &&
          batch.FGeomBatched[p.index] && !batch.FGeomConflict[p.index] &&
          batch.FGeomBuffer[p.index] == p.buffer && batch.FGeomOffset[p.index] == p.offset)
        {
          break;
        }
        id<MTLBuffer> buffer = p.buffer;
        if (p.uniformSlot >= 0 && uniforms && uniforms->Buffer)
        {
          buffer = uniforms->Buffer;
          [encoder setFragmentBuffer:buffer
                              offset:this->Internals->UniformSlotOffsets[p.uniformSlot]
                             atIndex:p.index];
          break;
        }
        [encoder setFragmentBuffer:buffer offset:p.offset atIndex:p.index];
        break;
      }
      case Cmd::SetFragmentTexture:
      {
        const auto& p = std::get<Cmd::SetTextureParams>(cmd.params);
        [encoder setFragmentTexture:p.texture atIndex:p.index];
        break;
      }
      case Cmd::SetFragmentSamplerState:
      {
        const auto& p = std::get<Cmd::SetSamplerParams>(cmd.params);
        [encoder setFragmentSamplerState:p.sampler atIndex:p.index];
        break;
      }
      case Cmd::SetCullMode:
        [encoder setCullMode:std::get<Cmd::SetCullModeParams>(cmd.params).mode];
        break;
      case Cmd::DrawPrimitives:
      {
        vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_BUNDLE_DRAW_COMMANDS, 1);
        const auto& p = std::get<Cmd::DrawPrimitivesParams>(cmd.params);
        if (p.instanceCount > 0)
        {
          [encoder drawPrimitives:p.primitiveType
                      vertexStart:p.vertexStart
                    vertexCount:p.vertexCount
                  instanceCount:p.instanceCount];
        }
        else
        {
          [encoder drawPrimitives:p.primitiveType
                      vertexStart:p.vertexStart
                    vertexCount:p.vertexCount];
        }
        break;
      }
      case Cmd::DrawIndexedPrimitives:
      {
        vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_BUNDLE_DRAW_COMMANDS, 1);
        const auto& p = std::get<Cmd::DrawIndexedPrimitivesParams>(cmd.params);
        [encoder drawIndexedPrimitives:p.primitiveType
                            indexCount:p.indexCount
                             indexType:p.indexType
                           indexBuffer:p.indexBuffer
                     indexBufferOffset:p.indexBufferOffset];
        break;
      }
    }
  }
}

//------------------------------------------------------------------------------
// 8C: Render bundle — rebuild by recording all geometry-related encoder commands.
// This captures pipeline states, buffer bindings, and draw calls into a cache
// that can be replayed on subsequent frames when geometry hasn't changed.
void vtkMetalPolyDataMapper::RebuildRenderBundle(
  void* mtlEncoder, vtkRenderer* ren, vtkActor* act)
{
  id<MTLRenderCommandEncoder> encoder = (id<MTLRenderCommandEncoder>)mtlEncoder;
  using Cmd = vtkMetalPolyDataMapperInternals::RenderBundleDrawCommand;
  using PSParams = Cmd::SetPipelineStateParams;
  using BufParams = Cmd::SetBufferParams;
  using TexParams = Cmd::SetTextureParams;
  using SampParams = Cmd::SetSamplerParams;
  using CullParams = Cmd::SetCullModeParams;
  using DrawParams = Cmd::DrawPrimitivesParams;
  using IdxParams = Cmd::DrawIndexedPrimitivesParams;

  bool recordedAnyDraw = false;
  auto& commands = this->Internals->Bundle.Commands;
  commands.clear();

  // Map the mapper's shared per-frame uniform buffers to their UniformSlots so
  // recorded bindings can be tagged and swapped for the current (renderer,
  // actor)'s copy at replay time. Only non-nil buffers are mapped (the record
  // sites below also guard on nil).
  std::map<id<MTLBuffer>, int> uniformSlotOf;
  auto mapSlot = [&uniformSlotOf](id<MTLBuffer> buffer, int slot) {
    if (buffer)
    {
      uniformSlotOf[buffer] = slot;
    }
  };
  mapSlot(this->Internals->SceneUniformBuffer, this->Internals->kUniformScene);
  mapSlot(this->Internals->MaterialUniformBuffer, this->Internals->kUniformMaterial);
  mapSlot(this->Internals->LightUniformBuffer, this->Internals->kUniformLight);
  mapSlot(this->Internals->CoincidentOffsetBuffer, this->Internals->kUniformCoincidentOffset);
  mapSlot(this->Internals->EdgeUniformBuffer, this->Internals->kUniformEdge);
  mapSlot(this->Internals->VertexColorBuffer, this->Internals->kUniformVertexColor);
  mapSlot(this->Internals->ClipPlaneBuffer, this->Internals->kUniformClipPlane);
  mapSlot(this->Internals->PropIdBuffer, this->Internals->kUniformPropId);
  mapSlot(this->Internals->EdgeColorUniformBuffer, this->Internals->kUniformEdgeColor);
  mapSlot(this->Internals->ThickLineLineWidthBuffer, this->Internals->kUniformThickLineWidth);
  mapSlot(this->Internals->MiterJoinSegmentCountBuffer, this->Internals->kUniformMiterJoinSegments);
  mapSlot(this->Internals->EdgeTubeSegmentCountBuffer, this->Internals->kUniformEdgeTubeSegments);

  // Helper lambdas to record encoder commands into the bundle
  auto recordPipeline = [&commands](id<MTLRenderPipelineState> pipeline) {
    if (DebugTextureMappedGeometryEnabled())
      fprintf(stderr, "[DBG-TMG-draw] SetPipeline %s\n",
        pipeline.label ? [pipeline.label UTF8String] : "?");
    Cmd cmd;
    cmd.type = Cmd::SetPipelineState;
    cmd.params = PSParams{ pipeline };
    commands.push_back(cmd);
  };
  auto recordVBuf = [&commands, &uniformSlotOf](id<MTLBuffer> buffer, NSUInteger offset, NSUInteger index) {
    Cmd cmd;
    cmd.type = Cmd::SetVertexBuffer;
    int slot = -1;
    auto it = uniformSlotOf.find(buffer);
    if (it != uniformSlotOf.end())
    {
      slot = it->second;
    }
    cmd.params = BufParams{ buffer, offset, index, slot };
    commands.push_back(cmd);
  };
  auto recordFBuf = [&commands, &uniformSlotOf](id<MTLBuffer> buffer, NSUInteger offset, NSUInteger index) {
    Cmd cmd;
    cmd.type = Cmd::SetFragmentBuffer;
    int slot = -1;
    auto it = uniformSlotOf.find(buffer);
    if (it != uniformSlotOf.end())
    {
      slot = it->second;
    }
    cmd.params = BufParams{ buffer, offset, index, slot };
    commands.push_back(cmd);
  };
  auto recordFTex = [&commands](id<MTLTexture> texture, NSUInteger index) {
    Cmd cmd;
    cmd.type = Cmd::SetFragmentTexture;
    cmd.params = TexParams{ texture, index };
    commands.push_back(cmd);
  };
  auto recordFSamp = [&commands](id<MTLSamplerState> sampler, NSUInteger index) {
    Cmd cmd;
    cmd.type = Cmd::SetFragmentSamplerState;
    cmd.params = SampParams{ sampler, index };
    commands.push_back(cmd);
  };
  auto recordCull = [&commands](MTLCullMode mode) {
    Cmd cmd;
    cmd.type = Cmd::SetCullMode;
    cmd.params = CullParams{ mode };
    commands.push_back(cmd);
  };
  auto recordDraw = [&commands, &recordedAnyDraw](MTLPrimitiveType ptype, NSUInteger vstart, NSUInteger vcount,
                        NSUInteger icount = 0) {
    if (DebugTextureMappedGeometryEnabled())
      fprintf(stderr, "[DBG-TMG-draw] DrawPrimitives ptype=%d vstart=%llu vcount=%llu instances=%llu\n",
        (int)ptype, (unsigned long long)vstart, (unsigned long long)vcount, (unsigned long long)icount);
    Cmd cmd;
    cmd.type = Cmd::DrawPrimitives;
    cmd.params = DrawParams{ ptype, vstart, vcount, icount };
    commands.push_back(cmd);
    recordedAnyDraw = true;
  };
  auto recordIdxDraw = [&commands, &recordedAnyDraw](MTLPrimitiveType ptype, NSUInteger indexCount, MTLIndexType itype,
                           id<MTLBuffer> ibuf, NSUInteger offset) {
    if (DebugTextureMappedGeometryEnabled())
      fprintf(stderr, "[DBG-TMG-draw] DrawIndexed ptype=%d indexCount=%llu itype=%d buf=%p offset=%llu\n",
        (int)ptype, (unsigned long long)indexCount, (int)itype, (void*)ibuf, (unsigned long long)offset);
    Cmd cmd;
    cmd.type = Cmd::DrawIndexedPrimitives;
    cmd.params = IdxParams{ ptype, indexCount, itype, ibuf, offset };
    commands.push_back(cmd);
    recordedAnyDraw = true;
  };

  int representation = act->GetProperty()->GetRepresentation();
  float lineWidth = static_cast<float>(act->GetProperty()->GetLineWidth());

  // Point-selection pass: draw every vertex as a point sprite instead of the
  // surface geometry (see RenderPiece for the scene point size). This also
  // gates the draw flags below so the surface/line/edge draws are skipped.
  vtkMetalHardwareSelector* sel = vtkMetalHardwareSelector::SafeDownCast(ren->GetSelector());
  const bool selectingPoints =
    sel && sel->GetFieldAssociation() == vtkDataObject::FIELD_ASSOCIATION_POINTS;

  // The tube-line families are specialized per lighting state (lit/unlit
  // variants via kLightingDisabled), so the availability and selection below
  // must consult the variant matching this actor's property lighting flag.
  const bool propLighting = act->GetProperty()->GetLighting();
  const bool tubeLightingDisabled = !propLighting;

  const bool isSurface = (representation == VTK_SURFACE);
  const bool isWireframe = (representation == VTK_WIREFRAME);
  const bool isPoints = (representation == VTK_POINTS);

  int peelMode = vtkMetalRenderWindow::SafeDownCast(ren->GetRenderWindow())->DepthPeelingMode;
  const bool peelPassActive = (peelMode != 0);
  vtkMetalRenderWindow* renWin =
      vtkMetalRenderWindow::SafeDownCast(ren->GetRenderWindow());
  const bool oitActive = renWin->OITActive;

  // During peel passes the relevant pipelines are TriangleInitPeelPipeline
  // (peelMode==1) and TrianglePeelPipeline (peelMode==2); fallback to
  // TrianglePipeline is invalid inside a peel pass.
  const bool standardLinePipelineAvailable = this->Internals->LinePipeline != nil;
  const bool thickLinesAvailable =
      lineWidth > 1.0f &&
      this->Internals->ThickLineSegmentCount > 0 &&
      (tubeLightingDisabled
        ? this->Internals->ThickLinePipelineUnlit != nil
        : this->Internals->ThickLinePipeline != nil);
  const bool miterLinesAvailable =
      lineWidth > 1.0f &&
      act->GetProperty()->GetLineJoin() == vtkProperty::LineJoinType::MiterJoin &&
      this->Internals->MiterJoinLineSegmentCount > 0 &&
      (tubeLightingDisabled
        ? this->Internals->MiterJoinLinePipelineUnlit != nil
        : this->Internals->MiterJoinLinePipeline != nil);

  // OIT accumulate variants of the line pipelines. During the OIT pass the
  // accumulate render pass provides RGBA16F + R16F attachments, so the standard
  // BGRA8 line pipelines cannot be used; these variants write the premultiplied
  // color / revealage pairs like the triangle OIT pipeline.
  const bool standardLineOITAvailable = this->Internals->LineOITPipeline != nil;
  const bool thickLinesOITAvailable =
      lineWidth > 1.0f &&
      this->Internals->ThickLineSegmentCount > 0 &&
      (tubeLightingDisabled
        ? this->Internals->ThickLineOITPipelineUnlit != nil
        : this->Internals->ThickLineOITPipeline != nil);
  const bool miterLinesOITAvailable =
      lineWidth > 1.0f &&
      act->GetProperty()->GetLineJoin() == vtkProperty::LineJoinType::MiterJoin &&
      this->Internals->MiterJoinLineSegmentCount > 0 &&
      (tubeLightingDisabled
        ? this->Internals->MiterJoinLineOITPipelineUnlit != nil
        : this->Internals->MiterJoinLineOITPipeline != nil);

  const bool trianglePipelineAvailable =
      this->Internals->TrianglePipeline ||
      (peelMode == 1 && this->Internals->TriangleInitPeelPipeline) ||
      (peelMode == 2 && this->Internals->TrianglePeelPipeline) ||
      (oitActive && this->Internals->TriangleOITPipeline);

  const bool drawTriangles =
      !selectingPoints &&
      isSurface &&
      this->Internals->HasTriangles &&
      trianglePipelineAvailable;

  // Lines are skipped during depth-peel passes (those pipelines write to the
  // peel targets). During OIT accumulate passes they ARE drawn, but only with
  // the OIT line pipelines that target the RGBA16F/R16F attachments — the
  // standard BGRA8 pipelines would mismatch the pass and draw nothing.
  const bool drawLines =
      !selectingPoints &&
      !peelPassActive &&
      (isSurface || isWireframe) &&
      this->Internals->HasLines &&
      this->Internals->LineIndexBuffer &&
      (oitActive
        ? (standardLineOITAvailable || thickLinesOITAvailable || miterLinesOITAvailable)
        : (standardLinePipelineAvailable || thickLinesAvailable || miterLinesAvailable));

  const bool drawEdgeOverlay =
      !selectingPoints &&
      this->UseLegacyEdgeOverlay &&
      isSurface &&
      act->GetProperty()->GetEdgeVisibility() &&
      this->Internals->HasEdgeOverlay &&
      this->Internals->EdgeIndexBuffer &&
      (this->Internals->EdgePipeline ||
       (lineWidth > 1.0f &&
        this->Internals->EdgeTubeSegmentCount > 0 &&
        ((tubeLightingDisabled
            ? this->Internals->MiterJoinLinePipelineUnlit
            : this->Internals->MiterJoinLinePipeline) ||
         (tubeLightingDisabled
            ? this->Internals->ThickLinePipelineUnlit
            : this->Internals->ThickLinePipeline))));

  const bool drawPointRepresentation =
      !selectingPoints &&
      (isPoints || this->Internals->HasVerts) &&
      this->Internals->PointVertexCount > 0 &&
      this->Internals->PointPositionBuffer;

  const bool drawVertexVisibilityDots =
      !selectingPoints &&
      !isPoints &&
      act->GetProperty()->GetVertexVisibility() &&
      this->Internals->PointVertexCount > 0 &&
      this->Internals->PointPositionBuffer;

  // --- Triangle drawing ---
  // Stream mask used to skip vertex buffers the specialized lean surface
  // pipeline does not read. Peel/OIT and the full-feature fallback keep all
  // bits set.
  uint32_t surfaceStreamMask = 0x3FFu; // all 10 surface feature bits
  bool skipTriangleDraw = false;
  if (drawTriangles)
  {
    if (peelMode == 1)
    {
      if (this->Internals->TriangleInitPeelPipeline)
      {
        recordPipeline(this->Internals->TriangleInitPeelPipeline);
      }
      else
      {
        vtkWarningMacro(<< "Missing init peel pipeline; skipping triangle draw in peel pass.");
        skipTriangleDraw = true;
      }
    }
    else if (peelMode == 2)
    {
      vtkMetalRenderWindow* peelRenWin =
          vtkMetalRenderWindow::SafeDownCast(ren->GetRenderWindow());
      if (this->Internals->TrianglePeelPipeline &&
          peelRenWin && peelRenWin->PeelFrontTexture && peelRenWin->PeelDepthTexture)
      {
        recordPipeline(this->Internals->TrianglePeelPipeline);
        recordFTex((__bridge id<MTLTexture>)peelRenWin->PeelFrontTexture, 1);
        recordFTex((__bridge id<MTLTexture>)peelRenWin->PeelDepthTexture, 2);
      }
      else
      {
        vtkWarningMacro(<< "Missing peel pipeline or textures; skipping triangle draw in peel pass.");
        skipTriangleDraw = true;
      }
    }
    else if (oitActive)
    {
      if (this->Internals->TriangleOITPipeline)
      {
        recordPipeline(this->Internals->TriangleOITPipeline);
      }
      else
      {
        vtkWarningMacro(<< "Missing OIT accumulate pipeline; skipping triangle draw.");
        skipTriangleDraw = true;
      }
    }
    else
    {
      // Surface pipeline specialized to the current feature set (the "GL way"):
      // computed per-frame in RenderPiece; the emit-IDs bit is added when a
      // hardware selector is active. The variant is created in
      // EnsurePipelineStates and cached; fall back to the full pipeline if the
      // specialized one is missing.
      const bool selectorActive = (ren->GetSelector() != nullptr);
      const uint32_t drawMask = this->Internals->SurfaceFeatureMask |
        (selectorActive ? this->Internals->kSurfaceFeatureEmitIds : 0u);
      // Key must match EnsurePipelineStates: (full shader library pointer,
      // mask | light count << 10 | first light type << 14). The effective
      // shader library pointer is set by EnsurePipelineStates during this same
      // RenderPiece call.
      const uint64_t drawKey =
        static_cast<uint64_t>(drawMask |
          (static_cast<uint32_t>(this->Internals->SurfaceLightCount) << 10) |
          (static_cast<uint32_t>(this->Internals->SurfaceLightType) << 14));
      const auto pipelineKey = std::make_pair(
        reinterpret_cast<uintptr_t>(this->Internals->EffectiveShaderLibrary), drawKey);
      auto it = this->Internals->TriangleSurfacePipelines.find(pipelineKey);
      id<MTLRenderPipelineState> triPipeline =
        (it != this->Internals->TriangleSurfacePipelines.end()) ? it->second.Pipeline : nil;
      if (!triPipeline)
      {
        triPipeline = this->Internals->TrianglePipeline;
      }
      else
      {
        surfaceStreamMask = drawMask;
      }
      recordPipeline(triPipeline);
    }
    if (!skipTriangleDraw)
    {
      recordVBuf(this->Internals->VertexPositionBuffer, 0, 0);
      if (this->Internals->VertexNormalBuffer)
      {
        recordVBuf(this->Internals->VertexNormalBuffer, 0, 1);
      }
      if ((surfaceStreamMask & this->Internals->kSurfaceFeatureColors) &&
          this->Internals->SurfaceColorBuffer)
      {
        recordVBuf(this->Internals->SurfaceColorBuffer, 0, 3);
      }
      if (this->Internals->MaterialUniformBuffer)
      {
        recordFBuf(this->Internals->MaterialUniformBuffer, 0, 0);
      }
      if (this->Internals->LightUniformBuffer)
      {
        recordFBuf(this->Internals->LightUniformBuffer, 0, 1);
      }
      if (this->Internals->SceneUniformBuffer)
      {
        recordVBuf(this->Internals->SceneUniformBuffer, 0, 2);
        recordFBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->CoincidentOffsetBuffer)
      {
        recordFBuf(this->Internals->CoincidentOffsetBuffer, 0, 3);
      }
      // Single-pass surface edges: fragment_main (TrianglePipeline / peel variants)
      // reads EdgeUniforms at buffer(4). Bind explicitly here; a retained binding
      // from an earlier 1px-line draw in the same pass is not guaranteed.
      if (this->Internals->EdgeUniformBuffer)
      {
        recordFBuf(this->Internals->EdgeUniformBuffer, 0, 4);
      }
      if (this->Internals->ClipPlaneBuffer)
      {
        recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5);
        recordVBuf(this->Internals->ClipPlaneBuffer, 0, 5);
      }
      if (surfaceStreamMask & this->Internals->kSurfaceFeatureEmitIds)
      {
        // P1-3: Fallback-safe cell ID binding for triangles (vertex stage)
        if (this->Internals->TriangleCellIdBuffer)
        {
          recordVBuf(this->Internals->TriangleCellIdBuffer, 0, 6);
        }
        else if (this->Internals->ZeroTriangleCellIdBuffer)
        {
          recordVBuf(this->Internals->ZeroTriangleCellIdBuffer, 0, 6);
        }

        if (this->Internals->CellPrimitiveIdBuffer)
        {
          recordFBuf(this->Internals->CellPrimitiveIdBuffer, 0, 7);
        }
        else if (this->Internals->ZeroCellPrimitiveIdBuffer)
        {
          recordFBuf(this->Internals->ZeroCellPrimitiveIdBuffer, 0, 7);
        }

        if (this->Internals->PropIdBuffer)
        {
          recordVBuf(this->Internals->PropIdBuffer, 0, 7);
        }
      }

      // Per-cell color port: per-primitive cell RGBA (texture(8), fetched
      // through the texture unit like GL's textureC). The 1x1 white
      // DefaultTexture covers the all-true full-feature pipelines used by
      // plain per-vertex actors — the shader only reads the texture when
      // kSceneFlagHasCellTexture is set.
      id<MTLTexture> cellColorTex = this->Internals->CellColorTexture;
      if (!cellColorTex)
      {
        cellColorTex = this->Internals->DefaultTexture;
      }
      recordFTex(cellColorTex, 8);

      // P1-3: Fallback-safe UV binding for triangles (vertex stage)
      if ((surfaceStreamMask & this->Internals->kSurfaceFeatureTexture) &&
          this->Internals->TriangleUVBuffer)
      {
        recordVBuf(this->Internals->TriangleUVBuffer, 0, 8);
      }
      else if ((surfaceStreamMask & this->Internals->kSurfaceFeatureTexture) &&
               this->Internals->ZeroTriangleUVBuffer)
      {
        recordVBuf(this->Internals->ZeroTriangleUVBuffer, 0, 8);
      }

      // P1-1B: Scalar-texture coloring — per-vertex scalar coordinates
      // (buffer(12)) and the LUT (fragment texture(9) / sampler(1)). Read only
      // by the specialized surface pipeline when kHasScalarLUT is on; plain
      // actors get a valid zero/white fallback binding.
      if (surfaceStreamMask & this->Internals->kSurfaceFeatureScalarLUT)
      {
        if (this->Internals->ScalarCoordBuffer)
        {
          recordVBuf(this->Internals->ScalarCoordBuffer, 0, 12);
        }
        else if (this->Internals->ZeroScalarCoordBuffer)
        {
          recordVBuf(this->Internals->ZeroScalarCoordBuffer, 0, 12);
        }
      }
      {
        id<MTLTexture> lutTex = this->Internals->ScalarLUTTexture;
        if (!lutTex)
        {
          lutTex = this->Internals->DefaultTexture;
        }
        id<MTLSamplerState> lutSamp = this->Internals->ScalarLUTSampler;
        if (!lutSamp)
        {
          lutSamp = this->Internals->DefaultSampler;
        }
        if (lutTex)
        {
          recordFTex(lutTex, 9);
        }
        if (lutSamp)
        {
          recordFSamp(lutSamp, 1);
        }
      }
      // 8D: Bind extra attribute buffers at buffer indices 16+
      {
        NSUInteger extraIdx = 16;
        for (const auto& attr : this->ExtraAttributes)
        {
          auto it = this->Internals->ExtraAttributeBuffers.find(attr.first);
          if (it != this->Internals->ExtraAttributeBuffers.end() && it->second)
          {
            recordVBuf(it->second, 0, extraIdx);
            ++extraIdx;
          }
        }
      }
      {
        id<MTLTexture> texToBind = this->Internals->ActorTexture;
        id<MTLSamplerState> samplerToBind = this->Internals->ActorSampler;
        if (!texToBind)
        {
          texToBind = this->Internals->DefaultTexture;
          samplerToBind = this->Internals->DefaultSampler;
        }
        if (texToBind)
        {
          recordFTex(texToBind, 0);
        }
        if (samplerToBind)
        {
          recordFSamp(samplerToBind, 0);
        }
      }
      if (act->GetProperty()->GetBackfaceCulling())
      {
        recordCull(MTLCullModeBack);
      }
      else if (act->GetProperty()->GetFrontfaceCulling())
      {
        recordCull(MTLCullModeFront);
      }
      else
      {
        recordCull(MTLCullModeNone);
      }
      if (this->Internals->SurfaceUsesIndexedEntry)
      {
        if (this->Internals->IndexBuffer && this->Internals->TriangleEdgeFlagBuffer &&
            this->Internals->TrianglePosBuffer)
        {
          recordVBuf(this->Internals->IndexBuffer, 0, 9);
          recordVBuf(this->Internals->TriangleEdgeFlagBuffer, 0, 10);
          recordVBuf(this->Internals->TrianglePosBuffer, 0, 11);
          recordDraw(MTLPrimitiveTypeTriangle, 0, this->Internals->TriangleIndexCount);
        }
        else
        {
          vtkWarningMacro(<< "Indexed surface entry buffers missing; skipping triangle draw.");
        }
      }
      else if (this->Internals->IndexBuffer)
      {
        recordIdxDraw(MTLPrimitiveTypeTriangle, this->Internals->TriangleIndexCount, MTLIndexTypeUInt32,
          this->Internals->IndexBuffer, 0);
      }
      else
      {
        recordDraw(MTLPrimitiveTypeTriangle, 0, this->Internals->TriangleVertexCount);
      }
    }
  }

  // --- Vertex visibility (dots on surface, skipped during depth-peel passes) ---
  if (!peelPassActive && !oitActive && drawVertexVisibilityDots)
  {
    float ptSize = act->GetProperty()->GetPointSize();
    if (ptSize > 1.0f && this->Internals->PointShapedPipeline)
    {
      recordPipeline(this->Internals->PointShapedPipeline);
      recordVBuf(this->Internals->PointPositionBuffer, 0, 0);
      recordVBuf(this->Internals->PointConnectivityBuffer, 0, 1);
      if (this->Internals->SceneUniformBuffer)
      {
        recordVBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->PointNormalBuffer)
      {
        recordVBuf(this->Internals->PointNormalBuffer, 0, 3);
      }
      if (this->Internals->PointColorBuffer)
      {
        recordVBuf(this->Internals->PointColorBuffer, 0, 4);
      }
      if (this->Internals->PointTangentBuffer)
      {
        recordVBuf(this->Internals->PointTangentBuffer, 0, 6);
      }
      if (this->Internals->PointUVBuffer)
      {
        recordVBuf(this->Internals->PointUVBuffer, 0, 7);
      }
      if (this->Internals->PointColorUVBuffer)
      {
        recordVBuf(this->Internals->PointColorUVBuffer, 0, 8);
      }

      if (this->Internals->PointCellIdBuffer)
      {
        recordVBuf(this->Internals->PointCellIdBuffer, 0, 11);
      }
      if (this->Internals->PropIdBuffer)
      {
        recordVBuf(this->Internals->PropIdBuffer, 0, 12);
      }
      if (this->Internals->MaterialUniformBuffer)
      {
        recordFBuf(this->Internals->MaterialUniformBuffer, 0, 0);
      }
      if (this->Internals->LightUniformBuffer)
      {
        recordFBuf(this->Internals->LightUniformBuffer, 0, 1);
      }
      if (this->Internals->SceneUniformBuffer)
      {
        recordFBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->CoincidentOffsetBuffer)
      {
        recordFBuf(this->Internals->CoincidentOffsetBuffer, 0, 3);
      }
      if (this->Internals->VertexColorBuffer)
      {
        recordFBuf(this->Internals->VertexColorBuffer, 0, 4);
      }
      if (this->Internals->ClipPlaneBuffer)
      {
        recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5);
      }
      recordDraw(MTLPrimitiveTypeTriangleStrip, 0, 4, this->Internals->PointVertexCount);
    }
    else if (this->Internals->PointPipeline)
    {
      recordPipeline(this->Internals->PointPipeline);
      recordVBuf(this->Internals->PointPositionBuffer, 0, 0);
      if (this->Internals->SceneUniformBuffer)
      {
        recordVBuf(this->Internals->SceneUniformBuffer, 0, 1);
      }
      if (this->Internals->PointNormalBuffer)
      {
        recordVBuf(this->Internals->PointNormalBuffer, 0, 2);
      }
      if (this->Internals->PointColorBuffer)
      {
        recordVBuf(this->Internals->PointColorBuffer, 0, 3);
      }
      if (this->Internals->PointTangentBuffer)
      {
        recordVBuf(this->Internals->PointTangentBuffer, 0, 6);
      }
      if (this->Internals->PointUVBuffer)
      {
        recordVBuf(this->Internals->PointUVBuffer, 0, 7);
      }
      if (this->Internals->PointColorUVBuffer)
      {
        recordVBuf(this->Internals->PointColorUVBuffer, 0, 8);
      }

      if (this->Internals->PointCellIdBuffer)
      {
        recordVBuf(this->Internals->PointCellIdBuffer, 0, 11);
      }
      if (this->Internals->PropIdBuffer)
      {
        recordVBuf(this->Internals->PropIdBuffer, 0, 12);
      }
      if (this->Internals->MaterialUniformBuffer)
      {
        recordFBuf(this->Internals->MaterialUniformBuffer, 0, 0);
      }
      if (this->Internals->LightUniformBuffer)
      {
        recordFBuf(this->Internals->LightUniformBuffer, 0, 1);
      }
      if (this->Internals->SceneUniformBuffer)
      {
        recordFBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->CoincidentOffsetBuffer)
      {
        recordFBuf(this->Internals->CoincidentOffsetBuffer, 0, 3);
      }
      if (this->Internals->VertexColorBuffer)
      {
        recordFBuf(this->Internals->VertexColorBuffer, 0, 4);
      }
      if (this->Internals->ClipPlaneBuffer)
      {
        recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5);
      }
      recordDraw(MTLPrimitiveTypePoint, 0, this->Internals->PointVertexCount);
    }
  }

  // --- Points (VTK_POINTS representation, skipped during depth-peel passes) ---
  if (!peelPassActive && !oitActive && drawPointRepresentation)
  {
    // When vertex cells are drawn as points under a surface/wireframe
    // representation, the point pass is restricted to the vert-cell points
    // (VertPointConnectivityBuffer), matching GL's PrimitivePoints pass;
    // otherwise all points are drawn (VTK_POINTS representation).
    const vtkIdType pointDrawCount = (this->Internals->VertPointVertexCount > 0)
        ? this->Internals->VertPointVertexCount
        : this->Internals->PointVertexCount;
    float ptSize = act->GetProperty()->GetPointSize();
    if (ptSize > 1.0f && this->Internals->PointShapedPipeline)
    {
      recordPipeline(this->Internals->PointShapedPipeline);
      recordVBuf(this->Internals->PointPositionBuffer, 0, 0);
      recordVBuf((this->Internals->VertPointVertexCount > 0)
          ? this->Internals->VertPointConnectivityBuffer
          : this->Internals->PointConnectivityBuffer, 0, 1);
      if (this->Internals->SceneUniformBuffer)
      {
        recordVBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->PointNormalBuffer)
      {
        recordVBuf(this->Internals->PointNormalBuffer, 0, 3);
      }
      if (this->Internals->PointColorBuffer)
      {
        recordVBuf(this->Internals->PointColorBuffer, 0, 4);
      }
      if (this->Internals->PointTangentBuffer)
      {
        recordVBuf(this->Internals->PointTangentBuffer, 0, 6);
      }
      if (this->Internals->PointUVBuffer)
      {
        recordVBuf(this->Internals->PointUVBuffer, 0, 7);
      }
      if (this->Internals->PointColorUVBuffer)
      {
        recordVBuf(this->Internals->PointColorUVBuffer, 0, 8);
      }

      if (this->Internals->PointCellIdBuffer)
      {
        recordVBuf(this->Internals->PointCellIdBuffer, 0, 11);
      }
      if (this->Internals->PropIdBuffer)
      {
        recordVBuf(this->Internals->PropIdBuffer, 0, 12);
      }
      if (this->Internals->MaterialUniformBuffer)
      {
        recordFBuf(this->Internals->MaterialUniformBuffer, 0, 0);
      }
      if (this->Internals->LightUniformBuffer)
      {
        recordFBuf(this->Internals->LightUniformBuffer, 0, 1);
      }
      if (this->Internals->SceneUniformBuffer)
      {
        recordFBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->CoincidentOffsetBuffer)
      {
        recordFBuf(this->Internals->CoincidentOffsetBuffer, 0, 3);
      }
      if (this->Internals->VertexColorBuffer)
      {
        recordFBuf(this->Internals->VertexColorBuffer, 0, 4);
      }
      if (this->Internals->ClipPlaneBuffer)
      {
        recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5);
      }
      recordDraw(MTLPrimitiveTypeTriangleStrip, 0, 4, pointDrawCount);
    }
    else if (this->Internals->PointPipeline)
    {
      recordPipeline(this->Internals->PointPipeline);
      recordVBuf(this->Internals->PointPositionBuffer, 0, 0);
      if (this->Internals->SceneUniformBuffer)
      {
        recordVBuf(this->Internals->SceneUniformBuffer, 0, 1);
      }
      if (this->Internals->PointNormalBuffer)
      {
        recordVBuf(this->Internals->PointNormalBuffer, 0, 2);
      }
      if (this->Internals->PointColorBuffer)
      {
        recordVBuf(this->Internals->PointColorBuffer, 0, 3);
      }
      if (this->Internals->PointTangentBuffer)
      {
        recordVBuf(this->Internals->PointTangentBuffer, 0, 6);
      }
      if (this->Internals->PointUVBuffer)
      {
        recordVBuf(this->Internals->PointUVBuffer, 0, 7);
      }
      if (this->Internals->PointColorUVBuffer)
      {
        recordVBuf(this->Internals->PointColorUVBuffer, 0, 8);
      }

      if (this->Internals->PointCellIdBuffer)
      {
        recordVBuf(this->Internals->PointCellIdBuffer, 0, 11);
      }
      if (this->Internals->PropIdBuffer)
      {
        recordVBuf(this->Internals->PropIdBuffer, 0, 12);
      }
      if (this->Internals->MaterialUniformBuffer)
      {
        recordFBuf(this->Internals->MaterialUniformBuffer, 0, 0);
      }
      if (this->Internals->LightUniformBuffer)
      {
        recordFBuf(this->Internals->LightUniformBuffer, 0, 1);
      }
      if (this->Internals->SceneUniformBuffer)
      {
        recordFBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->CoincidentOffsetBuffer)
      {
        recordFBuf(this->Internals->CoincidentOffsetBuffer, 0, 3);
      }
      if (this->Internals->VertexColorBuffer)
      {
        recordFBuf(this->Internals->VertexColorBuffer, 0, 4);
      }
      if (this->Internals->ClipPlaneBuffer)
      {
        recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5);
      }
      // When the pass is restricted to vertex-cell points (HasVerts under a
      // surface/wireframe representation), index into the position buffer via
      // the vert-point connectivity so vertex_point_main fetches the actual
      // vert-cell points instead of the first N vertices.
      if (this->Internals->VertPointVertexCount > 0 &&
        this->Internals->VertPointConnectivityBuffer)
      {
        recordIdxDraw(MTLPrimitiveTypePoint, pointDrawCount, MTLIndexTypeUInt32,
          this->Internals->VertPointConnectivityBuffer, 0);
      }
      else
      {
        recordDraw(MTLPrimitiveTypePoint, 0, pointDrawCount);
      }
    }
  }

  // --- Point selection: draw every vertex as a point sprite carrying the
  // point id (GL's point-picking pass renders all primitives as GL_POINTS;
  // see RenderPiece for the 6.0px scene point size). The shaped pipeline
  // honors scene.pointSize; the PointCellIdBuffer (identity + 1) feeds the
  // fragment's ID channel so the readback reports the actual point ids.
  if (selectingPoints && this->Internals->PointVertexCount > 0 &&
      this->Internals->PointPositionBuffer)
  {
    if (this->Internals->PointShapedPipeline)
    {
      recordPipeline(this->Internals->PointShapedPipeline);
      recordVBuf(this->Internals->PointPositionBuffer, 0, 0);
      recordVBuf(this->Internals->PointConnectivityBuffer, 0, 1);
      if (this->Internals->SceneUniformBuffer)
      {
        recordVBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->PointNormalBuffer)
      {
        recordVBuf(this->Internals->PointNormalBuffer, 0, 3);
      }
      if (this->Internals->PointColorBuffer)
      {
        recordVBuf(this->Internals->PointColorBuffer, 0, 4);
      }
      if (this->Internals->PointTangentBuffer)
      {
        recordVBuf(this->Internals->PointTangentBuffer, 0, 6);
      }
      if (this->Internals->PointUVBuffer)
      {
        recordVBuf(this->Internals->PointUVBuffer, 0, 7);
      }
      if (this->Internals->PointColorUVBuffer)
      {
        recordVBuf(this->Internals->PointColorUVBuffer, 0, 8);
      }

      if (this->Internals->PointCellIdBuffer)
      {
        recordVBuf(this->Internals->PointCellIdBuffer, 0, 11);
      }
      if (this->Internals->PropIdBuffer)
      {
        recordVBuf(this->Internals->PropIdBuffer, 0, 12);
      }
      if (this->Internals->MaterialUniformBuffer)
      {
        recordFBuf(this->Internals->MaterialUniformBuffer, 0, 0);
      }
      if (this->Internals->LightUniformBuffer)
      {
        recordFBuf(this->Internals->LightUniformBuffer, 0, 1);
      }
      if (this->Internals->SceneUniformBuffer)
      {
        recordFBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->CoincidentOffsetBuffer)
      {
        recordFBuf(this->Internals->CoincidentOffsetBuffer, 0, 3);
      }
      if (this->Internals->VertexColorBuffer)
      {
        recordFBuf(this->Internals->VertexColorBuffer, 0, 4);
      }
      if (this->Internals->ClipPlaneBuffer)
      {
        recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5);
      }
      recordDraw(MTLPrimitiveTypeTriangleStrip, 0, 4, this->Internals->PointVertexCount);
    }
    else if (this->Internals->PointPipeline)
    {
      recordPipeline(this->Internals->PointPipeline);
      recordVBuf(this->Internals->PointPositionBuffer, 0, 0);
      if (this->Internals->SceneUniformBuffer)
      {
        recordVBuf(this->Internals->SceneUniformBuffer, 0, 1);
      }
      if (this->Internals->PointNormalBuffer)
      {
        recordVBuf(this->Internals->PointNormalBuffer, 0, 2);
      }
      if (this->Internals->PointColorBuffer)
      {
        recordVBuf(this->Internals->PointColorBuffer, 0, 3);
      }
      if (this->Internals->PointTangentBuffer)
      {
        recordVBuf(this->Internals->PointTangentBuffer, 0, 6);
      }
      if (this->Internals->PointUVBuffer)
      {
        recordVBuf(this->Internals->PointUVBuffer, 0, 7);
      }
      if (this->Internals->PointColorUVBuffer)
      {
        recordVBuf(this->Internals->PointColorUVBuffer, 0, 8);
      }

      if (this->Internals->PointCellIdBuffer)
      {
        recordVBuf(this->Internals->PointCellIdBuffer, 0, 11);
      }
      if (this->Internals->PropIdBuffer)
      {
        recordVBuf(this->Internals->PropIdBuffer, 0, 12);
      }
      if (this->Internals->MaterialUniformBuffer)
      {
        recordFBuf(this->Internals->MaterialUniformBuffer, 0, 0);
      }
      if (this->Internals->LightUniformBuffer)
      {
        recordFBuf(this->Internals->LightUniformBuffer, 0, 1);
      }
      if (this->Internals->SceneUniformBuffer)
      {
        recordFBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->CoincidentOffsetBuffer)
      {
        recordFBuf(this->Internals->CoincidentOffsetBuffer, 0, 3);
      }
      if (this->Internals->VertexColorBuffer)
      {
        recordFBuf(this->Internals->VertexColorBuffer, 0, 4);
      }
      if (this->Internals->ClipPlaneBuffer)
      {
        recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5);
      }
      recordDraw(MTLPrimitiveTypePoint, 0, this->Internals->PointVertexCount);
    }
  }

  // --- Line drawing (skipped during depth-peel passes) ---
  if (!peelPassActive && drawLines)
  {
    auto lineJoinType = act->GetProperty()->GetLineJoin();
    bool useRoundCapLines = false;
    bool useMiterJoinLines = false;
    bool useThickLines = false;

    if (lineWidth > 1.0f)
    {
      // TODO: Re-enable round-cap lines once topology verification confirms
      // the CPU-side line-building pass produces correct round-cap vertices.
      if (lineJoinType == vtkProperty::LineJoinType::MiterJoin &&
               this->Internals->MiterJoinLineSegmentCount > 0 &&
               (tubeLightingDisabled
                 ? (oitActive
                     ? this->Internals->MiterJoinLineOITPipelineUnlit
                     : this->Internals->MiterJoinLinePipelineUnlit)
                 : (oitActive
                     ? this->Internals->MiterJoinLineOITPipeline
                     : this->Internals->MiterJoinLinePipeline)))
      {
        useMiterJoinLines = true;
      }
      else if (this->Internals->ThickLineSegmentCount > 0 &&
               (tubeLightingDisabled
                 ? (oitActive
                     ? this->Internals->ThickLineOITPipelineUnlit
                     : this->Internals->ThickLinePipelineUnlit)
                 : (oitActive
                     ? this->Internals->ThickLineOITPipeline
                     : this->Internals->ThickLinePipeline)))
      {
        // Fallback: thick lines for round-cap, no-join, and all other non-miter joins
        useThickLines = true;
      }
    }

    if (useRoundCapLines)
    {
      recordPipeline(tubeLightingDisabled
        ? (oitActive
            ? this->Internals->RoundCapLineOITPipelineUnlit
            : this->Internals->RoundCapLinePipelineUnlit)
        : (oitActive
            ? this->Internals->RoundCapLineOITPipeline
            : this->Internals->RoundCapLinePipeline));
      recordVBuf(this->Internals->VertexPositionBuffer, 0, 0);
      recordVBuf(this->Internals->LineIndexBuffer, 0, 1);
      if (this->Internals->SceneUniformBuffer)
      {
        recordVBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->SurfaceColorBuffer)
      {
        recordVBuf(this->Internals->SurfaceColorBuffer, 0, 3);
      }
      if (this->Internals->ThickLineLineWidthBuffer)
      {
        recordVBuf(this->Internals->ThickLineLineWidthBuffer, 0, 4);
      }
      if (this->Internals->LineSegmentCellIdBuffer)
      {
        recordVBuf(this->Internals->LineSegmentCellIdBuffer, 0, 5);
      }
      if (this->Internals->PropIdBuffer)
      {
        recordVBuf(this->Internals->PropIdBuffer, 0, 6);
      }
      if (this->Internals->MaterialUniformBuffer)
      {
        recordFBuf(this->Internals->MaterialUniformBuffer, 0, 0);
      }
      if (this->Internals->LightUniformBuffer)
      {
        recordFBuf(this->Internals->LightUniformBuffer, 0, 1);
      }
      if (this->Internals->SceneUniformBuffer)
      {
        recordFBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->CoincidentOffsetBuffer)
      {
        recordFBuf(this->Internals->CoincidentOffsetBuffer, 0, 3);
      }
      // Thick-line fragment stages test clip planes; the vertex stage uses
      // slot 5 for cell IDs, so bind only the fragment stage here.
      if (this->Internals->ClipPlaneBuffer)
      {
        recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5);
      }
      recordCull(MTLCullModeNone);
      recordDraw(MTLPrimitiveTypeTriangleStrip, 0, 36, this->Internals->RoundCapLineSegmentCount);
    }
    else if (useMiterJoinLines)
    {
      recordPipeline(tubeLightingDisabled
        ? (oitActive
            ? this->Internals->MiterJoinLineOITPipelineUnlit
            : this->Internals->MiterJoinLinePipelineUnlit)
        : (oitActive
            ? this->Internals->MiterJoinLineOITPipeline
            : this->Internals->MiterJoinLinePipeline));
      recordVBuf(this->Internals->VertexPositionBuffer, 0, 0);
      recordVBuf(this->Internals->LineIndexBuffer, 0, 1);
      if (this->Internals->SceneUniformBuffer)
      {
        recordVBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->SurfaceColorBuffer)
      {
        recordVBuf(this->Internals->SurfaceColorBuffer, 0, 3);
      }
      if (this->Internals->ThickLineLineWidthBuffer)
      {
        recordVBuf(this->Internals->ThickLineLineWidthBuffer, 0, 4);
      }
      if (this->Internals->LineSegmentCellIdBuffer)
      {
        recordVBuf(this->Internals->LineSegmentCellIdBuffer, 0, 5);
      }
      if (this->Internals->PropIdBuffer)
      {
        recordVBuf(this->Internals->PropIdBuffer, 0, 6);
      }
      if (this->Internals->MiterJoinSegmentCountBuffer)
      {
        recordVBuf(this->Internals->MiterJoinSegmentCountBuffer, 0, 7);
      }
      if (this->Internals->MaterialUniformBuffer)
      {
        recordFBuf(this->Internals->MaterialUniformBuffer, 0, 0);
      }
      if (this->Internals->LightUniformBuffer)
      {
        recordFBuf(this->Internals->LightUniformBuffer, 0, 1);
      }
      if (this->Internals->SceneUniformBuffer)
      {
        recordFBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->CoincidentOffsetBuffer)
      {
        recordFBuf(this->Internals->CoincidentOffsetBuffer, 0, 3);
      }
      // Thick-line fragment stages test clip planes; the vertex stage uses
      // slot 5 for cell IDs, so bind only the fragment stage here.
      if (this->Internals->ClipPlaneBuffer)
      {
        recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5);
      }
      recordCull(MTLCullModeNone);
      recordDraw(MTLPrimitiveTypeTriangleStrip, 0, 4, this->Internals->MiterJoinLineSegmentCount);
    }
    else if (useThickLines)
    {
      recordPipeline(tubeLightingDisabled
        ? (oitActive
            ? this->Internals->ThickLineOITPipelineUnlit
            : this->Internals->ThickLinePipelineUnlit)
        : (oitActive
            ? this->Internals->ThickLineOITPipeline
            : this->Internals->ThickLinePipeline));
      recordVBuf(this->Internals->VertexPositionBuffer, 0, 0);
      recordVBuf(this->Internals->LineIndexBuffer, 0, 1);
      if (this->Internals->SceneUniformBuffer)
      {
        recordVBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->SurfaceColorBuffer)
      {
        recordVBuf(this->Internals->SurfaceColorBuffer, 0, 3);
      }
      if (this->Internals->ThickLineLineWidthBuffer)
      {
        recordVBuf(this->Internals->ThickLineLineWidthBuffer, 0, 4);
      }
      if (this->Internals->LineSegmentCellIdBuffer)
      {
        recordVBuf(this->Internals->LineSegmentCellIdBuffer, 0, 5);
      }
      if (this->Internals->PropIdBuffer)
      {
        recordVBuf(this->Internals->PropIdBuffer, 0, 6);
      }
      if (this->Internals->MaterialUniformBuffer)
      {
        recordFBuf(this->Internals->MaterialUniformBuffer, 0, 0);
      }
      if (this->Internals->LightUniformBuffer)
      {
        recordFBuf(this->Internals->LightUniformBuffer, 0, 1);
      }
      if (this->Internals->SceneUniformBuffer)
      {
        recordFBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->CoincidentOffsetBuffer)
      {
        recordFBuf(this->Internals->CoincidentOffsetBuffer, 0, 3);
      }
      // Thick-line fragment stages test clip planes; the vertex stage uses
      // slot 5 for cell IDs, so bind only the fragment stage here.
      if (this->Internals->ClipPlaneBuffer)
      {
        recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5);
      }
      recordCull(MTLCullModeNone);
      recordDraw(MTLPrimitiveTypeTriangleStrip, 0, 4, this->Internals->ThickLineSegmentCount);
    }
    else
    {
      // Standard 1px lines
      recordPipeline(oitActive ? this->Internals->LineOITPipeline
                               : this->Internals->LinePipeline);
      recordVBuf(this->Internals->VertexPositionBuffer, 0, 0);
      if (this->Internals->VertexNormalBuffer)
      {
        recordVBuf(this->Internals->VertexNormalBuffer, 0, 1);
      }
      if (this->Internals->SurfaceColorBuffer)
      {
        recordVBuf(this->Internals->SurfaceColorBuffer, 0, 3);
      }
      if (this->Internals->MaterialUniformBuffer)
      {
        recordFBuf(this->Internals->MaterialUniformBuffer, 0, 0);
      }
      if (this->Internals->LightUniformBuffer)
      {
        recordFBuf(this->Internals->LightUniformBuffer, 0, 1);
      }
      if (this->Internals->SceneUniformBuffer)
      {
        recordVBuf(this->Internals->SceneUniformBuffer, 0, 2);
        recordFBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->CoincidentOffsetBuffer)
      {
        recordFBuf(this->Internals->CoincidentOffsetBuffer, 0, 3);
      }
      if (this->Internals->EdgeUniformBuffer)
      {
        recordFBuf(this->Internals->EdgeUniformBuffer, 0, 4);
      }

      // P1-1: Bind clip planes for 1px lines (both vertex and fragment stages)
      if (this->Internals->ClipPlaneBuffer)
      {
        recordVBuf(this->Internals->ClipPlaneBuffer, 0, 5);
        recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5);
      }

      // P1-3: Fallback-safe cell ID binding for lines (vertex stage)
      if (this->Internals->LineCellIdBuffer)
      {
        recordVBuf(this->Internals->LineCellIdBuffer, 0, 6);
      }
      else if (this->Internals->ZeroLineCellIdBuffer)
      {
        recordVBuf(this->Internals->ZeroLineCellIdBuffer, 0, 6);
      }

      if (this->Internals->PropIdBuffer)
      {
        recordVBuf(this->Internals->PropIdBuffer, 0, 7);
      }

      // P1-3: Fallback-safe UV binding for lines (vertex stage)
      if (this->Internals->TriangleUVBuffer)
      {
        recordVBuf(this->Internals->TriangleUVBuffer, 0, 8);
      }
      else if (this->Internals->ZeroTriangleUVBuffer)
      {
        recordVBuf(this->Internals->ZeroTriangleUVBuffer, 0, 8);
      }

      {
        id<MTLTexture> texToBind = this->Internals->ActorTexture;
        id<MTLSamplerState> samplerToBind = this->Internals->ActorSampler;
        if (!texToBind)
        {
          texToBind = this->Internals->DefaultTexture;
          samplerToBind = this->Internals->DefaultSampler;
        }
        if (texToBind)
        {
          recordFTex(texToBind, 0);
        }
        if (samplerToBind)
        {
          recordFSamp(samplerToBind, 0);
        }
      }
      // OIT 1px line fragment reads cellColorTex (texture 8), lutTexture (9),
      // lutSampler (1) via resolveCellColor, matching the triangle OIT bindings.
      if (oitActive)
      {
        id<MTLTexture> cellColorTex = this->Internals->CellColorTexture;
        if (!cellColorTex)
        {
          cellColorTex = this->Internals->DefaultTexture;
        }
        if (cellColorTex)
        {
          recordFTex(cellColorTex, 8);
        }
        id<MTLTexture> lutTex = this->Internals->ScalarLUTTexture;
        if (!lutTex)
        {
          lutTex = this->Internals->DefaultTexture;
        }
        id<MTLSamplerState> lutSamp = this->Internals->ScalarLUTSampler;
        if (!lutSamp)
        {
          lutSamp = this->Internals->DefaultSampler;
        }
        if (lutTex)
        {
          recordFTex(lutTex, 9);
        }
        if (lutSamp)
        {
          recordFSamp(lutSamp, 1);
        }
      }
      recordCull(MTLCullModeNone);
      recordIdxDraw(MTLPrimitiveTypeLine, this->Internals->LineIndexCount, MTLIndexTypeUInt32,
        this->Internals->LineIndexBuffer, 0);
    }
  }

  // --- Edge overlay (wireframe on surface, skipped during depth-peel passes) ---
  if (!peelPassActive && !oitActive && drawEdgeOverlay)
  {
    // When lineWidth > 1, polygon edges render as thick tubes (matching GL's
    // fake-tube edge rendering). Per-polygon closed-loop segments let the miter
    // join shader connect edges into continuous tubes. The join pipeline is only
    // valid for miter joins: pipelines are not released on property change, so a
    // stale miter pipeline must not be selected after switching to round/bevel.
    const bool lineIsMiter =
      act->GetProperty()->GetLineJoin() == vtkProperty::LineJoinType::MiterJoin;
    id<MTLRenderPipelineState> miterTubePipeline = lineIsMiter
      ? (tubeLightingDisabled
          ? this->Internals->MiterJoinLinePipelineUnlit
          : this->Internals->MiterJoinLinePipeline)
      : nil;
    id<MTLRenderPipelineState> thickTubePipeline =
      tubeLightingDisabled ? this->Internals->ThickLinePipelineUnlit
                           : this->Internals->ThickLinePipeline;
    const bool edgeTubes =
      lineWidth > 1.0f && this->Internals->EdgeTubeSegmentCount > 0 &&
      (miterTubePipeline || thickTubePipeline);

    if (edgeTubes)
    {
      recordPipeline(miterTubePipeline ? miterTubePipeline : thickTubePipeline);
      recordVBuf(this->Internals->EdgeVertexPositionBuffer, 0, 0);
      recordVBuf(this->Internals->EdgeTubeIndexBuffer, 0, 1);
      if (this->Internals->SceneUniformBuffer)
      {
        recordVBuf(this->Internals->SceneUniformBuffer, 0, 2);
        recordFBuf(this->Internals->SceneUniformBuffer, 0, 2);
      }
      if (this->Internals->EdgeSurfaceColorBuffer)
      {
        recordVBuf(this->Internals->EdgeSurfaceColorBuffer, 0, 3);
      }
      if (this->Internals->ThickLineLineWidthBuffer)
      {
        recordVBuf(this->Internals->ThickLineLineWidthBuffer, 0, 4);
      }
      if (this->Internals->EdgeTubeCellIdBuffer)
      {
        recordVBuf(this->Internals->EdgeTubeCellIdBuffer, 0, 5);
      }
      if (this->Internals->PropIdBuffer)
      {
        recordVBuf(this->Internals->PropIdBuffer, 0, 6);
      }
      if (miterTubePipeline && this->Internals->EdgeTubeSegmentCountBuffer)
      {
        recordVBuf(this->Internals->EdgeTubeSegmentCountBuffer, 0, 7);
      }
      if (this->Internals->MaterialUniformBuffer)
      {
        recordFBuf(this->Internals->MaterialUniformBuffer, 0, 0);
      }
      if (this->Internals->LightUniformBuffer)
      {
        recordFBuf(this->Internals->LightUniformBuffer, 0, 1);
      }
      if (this->Internals->CoincidentOffsetBuffer)
      {
        recordFBuf(this->Internals->CoincidentOffsetBuffer, 0, 3);
      }
      // P1-3: the thick/miter fragment shader reads clip planes from buffer(5).
      if (this->Internals->ClipPlaneBuffer)
      {
        recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5);
      }
      recordCull(MTLCullModeNone);
      recordDraw(MTLPrimitiveTypeTriangleStrip, 0, 4,
        this->Internals->EdgeTubeSegmentCount);
    }
    else
    {
      recordPipeline(this->Internals->EdgePipeline);
    recordVBuf(this->Internals->EdgeVertexPositionBuffer, 0, 0);
    if (this->Internals->EdgeVertexNormalBuffer)
    {
      recordVBuf(this->Internals->EdgeVertexNormalBuffer, 0, 1);
    }
    if (this->Internals->EdgeSurfaceColorBuffer)
    {
      recordVBuf(this->Internals->EdgeSurfaceColorBuffer, 0, 3);
    }
    if (this->Internals->SceneUniformBuffer)
    {
      recordVBuf(this->Internals->SceneUniformBuffer, 0, 2);
      recordFBuf(this->Internals->SceneUniformBuffer, 0, 2);
    }
      if (this->Internals->CoincidentOffsetBuffer)
      {
        recordFBuf(this->Internals->CoincidentOffsetBuffer, 0, 3);
      }
      if (this->Internals->EdgeColorUniformBuffer)
      {
        recordFBuf(this->Internals->EdgeColorUniformBuffer, 0, 4);
      }
      if (this->Internals->MaterialUniformBuffer)
      {
        recordFBuf(this->Internals->MaterialUniformBuffer, 0, 0);
      }
      // P1-3: Fallback-safe cell ID binding for edges (vertex stage)
      if (this->Internals->EdgeCellIdBuffer)
    {
      recordVBuf(this->Internals->EdgeCellIdBuffer, 0, 6);
    }
    else if (this->Internals->ZeroEdgeCellIdBuffer)
    {
      recordVBuf(this->Internals->ZeroEdgeCellIdBuffer, 0, 6);
    }

    if (this->Internals->PropIdBuffer)
    {
      recordVBuf(this->Internals->PropIdBuffer, 0, 7);
    }

    // P1-2: Bind edge UV buffer (vertex stage index 8)
    if (this->Internals->EdgeUVBuffer)
    {
      recordVBuf(this->Internals->EdgeUVBuffer, 0, 8);
    }
    else if (this->Internals->ZeroEdgeUVBuffer)
    {
      recordVBuf(this->Internals->ZeroEdgeUVBuffer, 0, 8);
    }

    // P1-1: Bind clip planes for edge overlay
    if (this->Internals->ClipPlaneBuffer)
    {
      recordVBuf(this->Internals->ClipPlaneBuffer, 0, 5);
      recordFBuf(this->Internals->ClipPlaneBuffer, 0, 5);
    }

      recordCull(MTLCullModeNone);
      recordIdxDraw(MTLPrimitiveTypeLine, this->Internals->EdgeIndexCount, MTLIndexTypeUInt32,
        this->Internals->EdgeIndexBuffer, 0);
    }
  }

  // Collect bundle validation state
  bool hasActorTexture = (this->Internals->ActorTexture != nil);
  bool vertexVisibility = act->GetProperty()->GetVertexVisibility();
  float pointSize = static_cast<float>(act->GetProperty()->GetPointSize());
  bool renderPointsAsSpheres = act->GetProperty()->GetRenderPointsAsSpheres();
  int point2DShape = static_cast<int>(act->GetProperty()->GetPoint2DShape());
  int lineJoin = static_cast<int>(act->GetProperty()->GetLineJoin());
  bool backfaceCulling = act->GetProperty()->GetBackfaceCulling();
  bool frontfaceCulling = act->GetProperty()->GetFrontfaceCulling();
  vtkMTimeType extraMTime = this->ExtraAttributesMTime.GetMTime();
  vtkMTimeType batchOverrideMTime = this->Internals->BatchOverrideMTime;

  // Mark bundle as valid and record the state that was used to create it
  this->Internals->Bundle.Valid = recordedAnyDraw;
  this->Internals->BundleGeometryMTime = this->Internals->CachedInputMTime;
  this->Internals->BundleRepresentation = representation;
  this->Internals->BundleEdgeVisibility = this->Internals->CachedEdgeVisibility;
  this->Internals->BundleLineWidth = lineWidth;
  this->Internals->BundleSampleCount = this->Internals->CachedSampleCount;
  this->Internals->BundlePeelMode = peelMode;
  this->Internals->BundleOITActive = oitActive;
  this->Internals->BundleTextureMTime = this->Internals->CachedTextureMTime;
  this->Internals->BundleHasActorTexture = hasActorTexture;
  this->Internals->BundleSelectorActive = (ren->GetSelector() != nullptr);
  this->Internals->BundleSelectingPoints = selectingPoints;
  this->Internals->BundleVertexVisibility = vertexVisibility;
  this->Internals->BundlePointSize = pointSize;
  this->Internals->BundleRenderPointsAsSpheres = renderPointsAsSpheres;
  this->Internals->BundlePoint2DShape = point2DShape;
  this->Internals->BundleLineJoin = lineJoin;
  this->Internals->BundleBackfaceCulling = backfaceCulling;
  this->Internals->BundleFrontfaceCulling = frontfaceCulling;
  this->Internals->BundleLighting = act->GetProperty()->GetLighting();
  this->Internals->BundleExtraAttributesMTime = extraMTime;
  this->Internals->BundleBatchOverrideMTime = batchOverrideMTime;
  this->Internals->BundleSurfaceFeatureMask = this->Internals->SurfaceFeatureMask;
  this->Internals->BundleSurfaceLightCount = this->Internals->SurfaceLightCount;
  this->Internals->BundleSurfaceLightType = this->Internals->SurfaceLightType;
  this->Internals->BundleEffectiveShaderLibrary = this->Internals->EffectiveShaderLibrary;
  {
    vtkShaderProperty* sp = act ? act->GetShaderProperty() : nullptr;
    this->Internals->BundleShaderPropertyMTime = sp ? sp->GetMTime() : 0;
  }

  // Precompute the buffer-bind batching table for replay (the scan was
  // previously repeated on every ReplayRenderBundle call). Uniform binds batch
  // when every recorded bind at that index maps to the same uniform slot.
  // Geometry (non-uniform) binds also batch when every recorded bind at that
  // index uses the same buffer and offset; this lets one ranged
  // setVertexBuffers:/setFragmentBuffers: call cover the whole draw instead of
  // a uniform range plus one ObjC dispatch per geometry buffer. An index that
  // mixes uniforms with geometry, or whose binds differ, stays individual.
  auto& batch = this->Internals->Bundle.Batch;
  batch = vtkMetalPolyDataMapperInternals::RenderBundle::BatchTable{};
  {
    constexpr int kShaderBufferCount = 13;
    for (const auto& bcmd : this->Internals->Bundle.Commands)
    {
      switch (bcmd.type)
      {
        case Cmd::SetVertexBuffer:
        {
          const auto& p = std::get<Cmd::SetBufferParams>(bcmd.params);
          if (p.index >= kShaderBufferCount)
          {
            break;
          }
          if (p.uniformSlot < 0)
          {
            batch.VNonUniform[p.index] = true;
            if (!batch.VGeomBatched[p.index])
            {
              batch.VGeomBatched[p.index] = true;
              batch.VGeomBuffer[p.index] = p.buffer;
              batch.VGeomOffset[p.index] = p.offset;
            }
            else if (batch.VGeomBuffer[p.index] != p.buffer ||
              batch.VGeomOffset[p.index] != p.offset)
            {
              batch.VGeomConflict[p.index] = true;
            }
            if (batch.VBatched[p.index])
            {
              batch.VGeomConflict[p.index] = true;
            }
          }
          else
          {
            if (batch.VGeomBatched[p.index])
            {
              batch.VGeomConflict[p.index] = true;
            }
            if (!batch.VBatched[p.index])
            {
              batch.VSlotAt[p.index] = p.uniformSlot;
              batch.VBatched[p.index] = true;
            }
            else if (batch.VSlotAt[p.index] != p.uniformSlot)
            {
              batch.VConflict[p.index] = true;
            }
          }
          break;
        }
        case Cmd::SetFragmentBuffer:
        {
          const auto& p = std::get<Cmd::SetBufferParams>(bcmd.params);
          if (p.index >= kShaderBufferCount)
          {
            break;
          }
          if (p.uniformSlot < 0)
          {
            batch.FNonUniform[p.index] = true;
            if (!batch.FGeomBatched[p.index])
            {
              batch.FGeomBatched[p.index] = true;
              batch.FGeomBuffer[p.index] = p.buffer;
              batch.FGeomOffset[p.index] = p.offset;
            }
            else if (batch.FGeomBuffer[p.index] != p.buffer ||
              batch.FGeomOffset[p.index] != p.offset)
            {
              batch.FGeomConflict[p.index] = true;
            }
            if (batch.FBatched[p.index])
            {
              batch.FGeomConflict[p.index] = true;
            }
          }
          else
          {
            if (batch.FGeomBatched[p.index])
            {
              batch.FGeomConflict[p.index] = true;
            }
            if (!batch.FBatched[p.index])
            {
              batch.FSlotAt[p.index] = p.uniformSlot;
              batch.FBatched[p.index] = true;
            }
            else if (batch.FSlotAt[p.index] != p.uniformSlot)
            {
              batch.FConflict[p.index] = true;
            }
          }
          break;
        }
        default:
          break;
      }
    }
    int vMin = kShaderBufferCount, vMax = -1;
    int fMin = kShaderBufferCount, fMax = -1;
    for (int i = 0; i < kShaderBufferCount; ++i)
    {
      const bool vUniform =
        batch.VBatched[i] && !batch.VConflict[i] && !batch.VNonUniform[i];
      const bool vGeom = batch.VGeomBatched[i] && !batch.VGeomConflict[i];
      if (vUniform || vGeom)
      {
        batch.AnyBatched = true;
        vMin = std::min(vMin, i);
        vMax = std::max(vMax, i);
      }
      const bool fUniform =
        batch.FBatched[i] && !batch.FConflict[i] && !batch.FNonUniform[i];
      const bool fGeom = batch.FGeomBatched[i] && !batch.FGeomConflict[i];
      if (fUniform || fGeom)
      {
        batch.AnyBatched = true;
        fMin = std::min(fMin, i);
        fMax = std::max(fMax, i);
      }
    }
    batch.VRangeStart = vMin;
    batch.VRangeLen = (vMax >= vMin) ? (vMax - vMin + 1) : 0;
    batch.FRangeStart = fMin;
    batch.FRangeLen = (fMax >= fMin) ? (fMax - fMin + 1) : 0;
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::EnsureRequiredBindingFallbacks(void* mtlDevice)
{
  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  const vtkIdType vertexCount =
      this->Internals->VertexPositionBuffer
          ? static_cast<vtkIdType>(
                [this->Internals->VertexPositionBuffer length] /
                (3 * sizeof(float)))
          : 0;

  const vtkIdType edgeVertexCount = this->Internals->EdgeVertexCount;

  // Zero cell ID buffers
  if (vertexCount > 0)
  {
    if (!this->Internals->ZeroTriangleCellIdBuffer)
    {
      id<MTLBuffer> buffer =
          CreateZeroBuffer(device, static_cast<size_t>(vertexCount) * sizeof(uint32_t));
      if (!buffer)
      {
        vtkErrorMacro(<< "Failed to allocate ZeroTriangleCellIdBuffer (" << vertexCount << " entries)");
      }
      vtkMetalMRC::AssignConsumed(this->Internals->ZeroTriangleCellIdBuffer, buffer);
    }

    if (!this->Internals->ZeroLineCellIdBuffer)
    {
      id<MTLBuffer> buffer =
          CreateZeroBuffer(device, static_cast<size_t>(vertexCount) * sizeof(uint32_t));
      if (!buffer)
      {
        vtkErrorMacro(<< "Failed to allocate ZeroLineCellIdBuffer (" << vertexCount << " entries)");
      }
      vtkMetalMRC::AssignConsumed(this->Internals->ZeroLineCellIdBuffer, buffer);
    }

    if (!this->Internals->ZeroTriangleUVBuffer)
    {
      id<MTLBuffer> buffer =
          CreateZeroBuffer(device, static_cast<size_t>(vertexCount) * 2 * sizeof(float));
      if (!buffer)
      {
        vtkErrorMacro(<< "Failed to allocate ZeroTriangleUVBuffer (" << vertexCount << " entries)");
      }
      vtkMetalMRC::AssignConsumed(this->Internals->ZeroTriangleUVBuffer, buffer);
    }

    // Zero scalar-coordinate fallback (float2 per vertex, buffer(12)). The
    // scalar-texture surface pipelines only read it when the specialized
    // kHasScalarLUT constant is active (HasScalarLUT), but a valid binding keeps
    // the full-behavior variants safe if they are ever selected for a
    // scalar-texture actor.
    if (!this->Internals->ZeroScalarCoordBuffer)
    {
      id<MTLBuffer> buffer =
          CreateZeroBuffer(device, static_cast<size_t>(vertexCount) * 2 * sizeof(float));
      if (!buffer)
      {
        vtkErrorMacro(<< "Failed to allocate ZeroScalarCoordBuffer (" << vertexCount << " entries)");
      }
      vtkMetalMRC::AssignConsumed(this->Internals->ZeroScalarCoordBuffer, buffer);
    }

    // Zero per-primitive cell-id fallback, sized to the triangle count so the
    // all-true full-feature pipelines (which reference buffer(7) for the
    // exact-cell-id pick path) never read out of range for plain per-vertex
    // actors. The cell-color path now samples a texture (texture(8)) whose
    // fallback is the 1x1 white DefaultTexture, only read when the runtime
    // cell-texture flag is set.
    const vtkIdType primCount = vertexCount / 3;
    if (primCount > 0)
    {
      if (!this->Internals->ZeroCellPrimitiveIdBuffer)
      {
        id<MTLBuffer> buffer =
            CreateZeroBuffer(device, static_cast<size_t>(primCount) * sizeof(uint32_t));
        if (!buffer)
        {
          vtkErrorMacro(<< "Failed to allocate ZeroCellPrimitiveIdBuffer (" << primCount << " entries)");
        }
        vtkMetalMRC::AssignConsumed(this->Internals->ZeroCellPrimitiveIdBuffer, buffer);
      }
    }
  }

  if (edgeVertexCount > 0)
  {
    if (!this->Internals->ZeroEdgeCellIdBuffer)
    {
      id<MTLBuffer> buffer =
          CreateZeroBuffer(device, static_cast<size_t>(edgeVertexCount) * sizeof(uint32_t));
      if (!buffer)
      {
        vtkErrorMacro(<< "Failed to allocate ZeroEdgeCellIdBuffer (" << edgeVertexCount << " entries)");
      }
      vtkMetalMRC::AssignConsumed(this->Internals->ZeroEdgeCellIdBuffer, buffer);
    }

    if (!this->Internals->ZeroEdgeUVBuffer)
    {
      id<MTLBuffer> buffer =
          CreateZeroBuffer(device, static_cast<size_t>(edgeVertexCount) * 2 * sizeof(float));
      if (!buffer)
      {
        vtkErrorMacro(<< "Failed to allocate ZeroEdgeUVBuffer (" << edgeVertexCount << " entries)");
      }
      vtkMetalMRC::AssignConsumed(this->Internals->ZeroEdgeUVBuffer, buffer);
    }
  }

  // Prop ID buffer should always exist if anything is drawable.
  if (!this->Internals->PropIdBuffer)
  {
    PickIds ids = { 0, 0 };
    id<MTLBuffer> buffer =
        [device newBufferWithBytes:&ids
                            length:sizeof(PickIds)
                           options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->PropIdBuffer, buffer);
  }

  // Clip plane buffer should always exist.
  if (!this->Internals->ClipPlaneBuffer)
  {
    float cp[28] = {};
    id<MTLBuffer> buffer =
        [device newBufferWithBytes:cp
                            length:sizeof(cp)
                           options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->ClipPlaneBuffer, buffer);
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::RenderPiece(vtkRenderer* ren, vtkActor* act)
{
  vtkMetalRenderWindow* renWin = vtkMetalRenderWindow::SafeDownCast(ren->GetRenderWindow());
  if (!renWin || !renWin->GetMetalDevice())
  {
    return;
  }

  vtkMetalProfileScope renderPieceScope(VTK_METAL_PROFILE_MAPPER_RENDER_PIECE);
  vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_MAPPER_CALLS, 1);

  // Cache render window for use by Ensure* methods
  this->Internals->CachedRenderWindow = renWin;

  vtkPolyData* input = this->GetInput();
  if (!input)
  {
    return;
  }

  // Pull data through the input pipeline (matching vtkOpenGLPolyDataMapper).
  // Without this, mappers fed by an intermediate filter (e.g. the
  // vtkGeometryFilter inside vtkDataSetMapper, or reader pipelines) render
  // empty, since the renderer only updates the mapper's direct input.
  if (!this->Static)
  {
    vtkMetalProfileScope inputUpdateScope(VTK_METAL_PROFILE_MAPPER_INPUT_UPDATE);
    vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_MAPPER_INPUT_UPDATES, 1);
    this->GetInputAlgorithm()->Update();
  }

  // 8A: Invalidate all pipeline states when MSAA sample count changes
  int currentSampleCount = renWin->GetEffectiveSampleCount();
  if (currentSampleCount != this->Internals->CachedSampleCount)
  {
    this->Internals->ReleasePipelines();
    this->Internals->CachedSampleCount = currentSampleCount;
  }

  @autoreleasepool
  {
    id<MTLDevice> device = (id<MTLDevice>)renWin->GetMetalDevice();

    // Point-selection pass: when the hardware selector targets points, GL
    // renders every primitive as a GL_POINTS sprite carrying the vertex id
    // (vtkOpenGLPolyDataMapper::RenderPieceStart/PointPicking). The Metal
    // bundle records the equivalent point-sprite draw instead of the surface
    // geometry, so this flag keys the scene point size, the pipeline-setup
    // gate and the bundle rebuild.
    vtkMetalHardwareSelector* sel = vtkMetalHardwareSelector::SafeDownCast(ren->GetSelector());
    const bool selectingPoints =
      sel && sel->GetFieldAssociation() == vtkDataObject::FIELD_ASSOCIATION_POINTS;

    vtkMTimeType currentMTime = input->GetMTime();
    vtkMTimeType extraMTime = this->ExtraAttributesMTime.GetMTime();
    int representation = act->GetProperty()->GetRepresentation();
    bool edgeVisibility = act->GetProperty()->GetEdgeVisibility();
    float lineWidth = static_cast<float>(act->GetProperty()->GetLineWidth());

    vtkMTimeType scalarMTime = this->GetMTime();
    if (this->GetLookupTable())
    {
      scalarMTime = std::max(scalarMTime,
        static_cast<vtkMTimeType>(this->GetLookupTable()->GetMTime()));
    }

    // P2-1: only the property state that BuildGeometryBuffers bakes into the
    // color buffers (and edge color buffers) may force a geometry rebuild.
    // Uniform-only property changes (lighting, ambient, diffuse, specular,
    // metallic, roughness, interpolation, ...) are pushed through the material
    // uniforms every frame and must not wipe the geometry/bundle/uniform caches.
    double propColor[3] = { 0.0, 0.0, 0.0 };
    double propEdgeColor[3] = { 0.0, 0.0, 0.0 };
    double propOpacity = 1.0;
    double propEdgeOpacity = 1.0;
    if (vtkProperty* prop = act ? act->GetProperty() : nullptr)
    {
      prop->GetColor(propColor);
      prop->GetEdgeColor(propEdgeColor);
      propOpacity = prop->GetOpacity();
      propEdgeOpacity = prop->GetEdgeOpacity();
    }
    const bool propBufferStateChanged =
      propColor[0] != this->Internals->CachedPropColor[0] ||
      propColor[1] != this->Internals->CachedPropColor[1] ||
      propColor[2] != this->Internals->CachedPropColor[2] ||
      propEdgeColor[0] != this->Internals->CachedPropEdgeColor[0] ||
      propEdgeColor[1] != this->Internals->CachedPropEdgeColor[1] ||
      propEdgeColor[2] != this->Internals->CachedPropEdgeColor[2] ||
      propOpacity != this->Internals->CachedPropOpacity ||
      propEdgeOpacity != this->Internals->CachedPropEdgeOpacity;

    vtkMTimeType batchOverrideMTime = this->Internals->BatchOverrideMTime;

    // VBO coordinate shift/scale (mirrors vtkOpenGLVertexBufferObject::
    // UpdateShiftScale). The computed values are baked into the geometry
    // buffers in BuildGeometryBuffers and the inverse affine transform is
    // folded into the scene model matrix below, so whenever the values change
    // the geometry must be rebuilt — the gate below forces that. With
    // DISABLE_SHIFT_SCALE (and for near-origin data under AUTO_SHIFT_SCALE) the
    // identity values are kept and nothing changes.
    bool vboShiftScaleChanged = false;
    vtkDataArray* pointsArray =
      input->GetPoints() ? input->GetPoints()->GetData() : nullptr;
    if (pointsArray)
    {
      int ssMethod = this->GetVBOShiftScaleMethod();
      const bool cameraRelative = (ssMethod == vtkPolyDataMapper::NEAR_PLANE_SHIFT_SCALE ||
        ssMethod == vtkPolyDataMapper::FOCAL_POINT_SHIFT_SCALE);
      vtkCamera* vboCam = cameraRelative ? ren->GetActiveCamera() : nullptr;
      const vtkMTimeType vboPointsMTime = pointsArray->GetMTime();
      const vtkMTimeType vboCamMTime = vboCam ? vboCam->GetMTime() : 0;
      const vtkMTimeType vboActMTime = cameraRelative ? (act ? act->GetMTime() : 0) : 0;
      // vtkDataArray::GetRange is uncached, so skip the full range scan when the
      // point array, shift method, and (for camera-relative methods) the camera
      // and actor transforms are unchanged since the last computation.
      const bool vboCacheHit = this->Internals->VBOCacheValid &&
        this->Internals->VBOCachePoints == pointsArray &&
        this->Internals->VBOCachePointsMTime == vboPointsMTime &&
        this->Internals->VBOCacheMethod == ssMethod &&
        this->Internals->VBOCacheCameraMTime == vboCamMTime &&
        this->Internals->VBOCacheActorMTime == vboActMTime;
      bool enabled = false;
      double shift[3] = { 0.0, 0.0, 0.0 };
      double scale[3] = { 1.0, 1.0, 1.0 };

      if (vboCacheHit)
      {
        enabled = this->Internals->VBOShiftScaleEnabled;
        shift[0] = this->Internals->VBOShift[0];
        shift[1] = this->Internals->VBOShift[1];
        shift[2] = this->Internals->VBOShift[2];
        scale[0] = this->Internals->VBOScale[0];
        scale[1] = this->Internals->VBOScale[1];
        scale[2] = this->Internals->VBOScale[2];
      }
      else if (ssMethod != vtkPolyDataMapper::DISABLE_SHIFT_SCALE)
      {
        if (ssMethod == vtkPolyDataMapper::AUTO_SHIFT_SCALE)
        {
          // diag2 / dist2 heuristic from the GL VBO: enable only when the data
          // is far from the origin relative to its size, or huge when near it.
          double diag2 = 0.0;
          double dist2 = 0.0;
          int comps = pointsArray->GetNumberOfComponents();
          for (int i = 0; i < comps; ++i)
          {
            double range[2];
            pointsArray->GetRange(range, i);
            double delta = range[1] - range[0];
            diag2 += delta * delta;
            double dshift = 0.5 * (range[1] + range[0]);
            dist2 += dshift * dshift;
          }
          enabled =
            (diag2 > 0 &&
              (std::fabs(dist2) / diag2 > 1.0e6 || std::fabs(std::log10(diag2)) > 3.0)) ||
            (diag2 == 0 && dist2 > 1.0e6);
        }
        else
        {
          enabled = true;
        }

        if (enabled)
        {
          if (ssMethod == vtkPolyDataMapper::AUTO_SHIFT_SCALE ||
            ssMethod == vtkPolyDataMapper::ALWAYS_AUTO_SHIFT_SCALE)
          {
            // Bounds-based shift/scale: shift to the center, scale by extent.
            for (int i = 0; i < 3; ++i)
            {
              double range[2];
              pointsArray->GetRange(range, i);
              shift[i] = 0.5 * (range[1] + range[0]);
              double delta = range[1] - range[0];
              scale[i] = (delta > 0) ? (1.0 / delta) : 1.0;
            }
          }
          else if (ssMethod == vtkPolyDataMapper::AUTO_SHIFT)
          {
            for (int i = 0; i < 3; ++i)
            {
              double range[2];
              pointsArray->GetRange(range, i);
              shift[i] = 0.5 * (range[1] + range[0]);
            }
          }
          else if (ssMethod == vtkPolyDataMapper::NEAR_PLANE_SHIFT_SCALE ||
            ssMethod == vtkPolyDataMapper::FOCAL_POINT_SHIFT_SCALE)
          {
            // Camera-based shift/scale pushed through the inverse actor matrix.
            vtkCamera* cam = ren->GetActiveCamera();
            if (cam)
            {
              double* ishift = cam->GetNearPlaneShift();
              double iscale = cam->GetNearPlaneScale();
              if (ssMethod == vtkPolyDataMapper::FOCAL_POINT_SHIFT_SCALE)
              {
                ishift = cam->GetFocalPointShift();
                iscale = cam->GetFocalPointScale();
              }
              double amatrix[16];
              act->GetMatrix(amatrix);
              double imatrix[16];
              vtkMatrix4x4::Invert(amatrix, imatrix);
              double tmp[4];
              tmp[0] = ishift[0];
              tmp[1] = ishift[1];
              tmp[2] = ishift[2];
              tmp[3] = 1.0;
              vtkMatrix4x4::MultiplyPoint(imatrix, tmp, tmp);
              shift[0] = tmp[0] / tmp[3];
              shift[1] = tmp[1] / tmp[3];
              shift[2] = tmp[2] / tmp[3];
              tmp[0] = iscale;
              tmp[1] = iscale;
              tmp[2] = iscale;
              tmp[3] = 1.0;
              vtkMatrix4x4::MultiplyPoint(imatrix, tmp, tmp);
              scale[0] = tmp[0] ? (tmp[3] / tmp[0]) : 1.0;
              scale[1] = tmp[1] ? (tmp[3] / tmp[1]) : 1.0;
              scale[2] = tmp[2] ? (tmp[3] / tmp[2]) : 1.0;
            }
            else
            {
              enabled = false;
            }
          }
        }
      }

      bool changed =
        enabled != this->Internals->VBOShiftScaleEnabled ||
        shift[0] != this->Internals->VBOShift[0] ||
        shift[1] != this->Internals->VBOShift[1] ||
        shift[2] != this->Internals->VBOShift[2] ||
        scale[0] != this->Internals->VBOScale[0] ||
        scale[1] != this->Internals->VBOScale[1] ||
        scale[2] != this->Internals->VBOScale[2];
      if (changed)
      {
        this->Internals->VBOShiftScaleEnabled = enabled;
        this->Internals->VBOShift[0] = shift[0];
        this->Internals->VBOShift[1] = shift[1];
        this->Internals->VBOShift[2] = shift[2];
        this->Internals->VBOScale[0] = scale[0];
        this->Internals->VBOScale[1] = scale[1];
        this->Internals->VBOScale[2] = scale[2];
        vboShiftScaleChanged = true;
      }

      this->Internals->VBOCacheValid = true;
      this->Internals->VBOCachePoints = pointsArray;
      this->Internals->VBOCachePointsMTime = vboPointsMTime;
      this->Internals->VBOCacheMethod = ssMethod;
      this->Internals->VBOCacheCameraMTime = vboCamMTime;
      this->Internals->VBOCacheActorMTime = vboActMTime;
    }
    else
    {
      this->Internals->VBOCacheValid = false;
    }

    // P2-1: do not key the geometry rebuild on the actor MTime. Transform,
    // visibility, texture, pickability, etc. do not change the geometry buffers
    // (positions stay in model space and the model/normal matrices are updated
    // through their own uniform caches); everything geometry-affecting that the
    // builder reads from the actor comes from its vtkProperty, whose MTime is
    // already folded into scalarMTime above. Keying on the actor MTime wiped
    // every buffer, invalidated the bundle, and cleared the uniform caches on
    // every translate/rotate of an animated actor.
    if (currentMTime != this->Internals->CachedInputMTime ||
        representation != this->Internals->CachedRepresentation ||
        edgeVisibility != this->Internals->CachedEdgeVisibility ||
        extraMTime != this->Internals->CachedExtraAttributesMTime ||
        scalarMTime != this->Internals->CachedScalarMTime ||
        batchOverrideMTime != this->Internals->CachedBatchOverrideMTime ||
        propBufferStateChanged ||
        vboShiftScaleChanged)
    {
      this->Internals->ReleaseBuffers();
      this->Internals->CachedInputMTime = currentMTime;
      this->Internals->CachedRepresentation = representation;
      this->Internals->CachedEdgeVisibility = edgeVisibility;
      this->Internals->CachedExtraAttributesMTime = extraMTime;
      this->Internals->CachedScalarMTime = scalarMTime;
      this->Internals->CachedBatchOverrideMTime = batchOverrideMTime;
      this->Internals->CachedPropColor[0] = propColor[0];
      this->Internals->CachedPropColor[1] = propColor[1];
      this->Internals->CachedPropColor[2] = propColor[2];
      this->Internals->CachedPropEdgeColor[0] = propEdgeColor[0];
      this->Internals->CachedPropEdgeColor[1] = propEdgeColor[1];
      this->Internals->CachedPropEdgeColor[2] = propEdgeColor[2];
      this->Internals->CachedPropOpacity = propOpacity;
      this->Internals->CachedPropEdgeOpacity = propEdgeOpacity;
      this->BuildGeometryBuffers((void*)device, input, act);
    }

    // Keep the actor texture up to date before computing the surface feature
    // mask and scene flags: a textured actor must never take a texture-less
    // surface pipeline, including on the first frame before the texture upload.
    {
      vtkMetalProfileScope updateTextureScope(VTK_METAL_PROFILE_MAPPER_UPDATE_TEXTURE);
      this->UpdateActorTexture((void*)device, act);
    }

    // Coincident offset state must be known before the surface feature mask is
    // computed: a nonzero polygon factor/units selects the depth-writing
    // fragment variant (kSurfaceFeatureDepthOffset).
    this->UpdateCoincidentOffsetUniforms((void*)device, act);

    // Surface feature mask (the "GL way"): mirrors the feature set GL conditions
    // on when it compiles a surface shader. The mask keys the specialized
    // triangle pipelines; a plain opaque surface (no scalar colors, no texture,
    // no alpha, no backface property, no single-pass edges) yields a lean
    // program. The emit-IDs bit is added at draw time when a hardware selector
    // is active.
    uint32_t featureMask = 0;
    // Per-cell colors are resolved per-primitive via the cell-color buffer
    // (kSurfaceFeatureCellTexture), so no per-vertex colors are baked and the
    // lean pipeline skips the vertexColor stream. Scalar-texture mode also needs
    // the color stream enabled: the fragment shader reads in.vertexColor.a as the
    // baked actor/block opacity for the LUT path.
    if (this->Internals->CellColorCount == 0 &&
        (this->Internals->HasSurfaceColors || this->Internals->HasScalarLUT))
    {
      featureMask |= this->Internals->kSurfaceFeatureColors;
    }
    if (this->Internals->CellColorCount > 0)
    {
      featureMask |= this->Internals->kSurfaceFeatureCellTexture;
    }
    if (this->Internals->HasScalarLUT)
    {
      featureMask |= this->Internals->kSurfaceFeatureScalarLUT;
    }
    // Property lighting disabled: bake it into the surface pipeline (the GL
    // complexity-0 analog via function constant 16) so the unlit surface
    // compiles with the Phong loop removed.
    if (!act->GetProperty()->GetLighting())
    {
      featureMask |= this->Internals->kSurfaceFeatureLightingDisabled;
    }
    if (this->Internals->ActorTexture)
    {
      featureMask |= this->Internals->kSurfaceFeatureTexture;
    }
    if (this->Internals->HasSurfaceAlpha)
    {
      featureMask |= this->Internals->kSurfaceFeatureAlpha;
    }
    if (act->GetBackfaceProperty() != nullptr)
    {
      featureMask |= this->Internals->kSurfaceFeatureBackface;
    }
    if (this->Internals->SurfaceUsesIndexedEntry)
    {
      featureMask |= this->Internals->kSurfaceFeatureEdges;
    }
    if (this->Internals->SurfaceNeedsDepthWrite)
    {
      featureMask |= this->Internals->kSurfaceFeatureDepthOffset;
    }
    this->Internals->SurfaceFeatureMask = featureMask;

    // P3-3A: Track line width changes (buffer updated at draw time)
    this->Internals->CachedLineWidth = lineWidth;

    bool hasGeometry = this->Internals->HasTriangles || this->Internals->HasLines ||
                       this->Internals->HasEdgeOverlay ||
                       this->Internals->PointVertexCount > 0;
    if (!hasGeometry)
    {
      return;
    }

    bool needPointPipelines =
      (representation == VTK_POINTS || this->Internals->HasVerts) ||
      (act->GetProperty()->GetVertexVisibility() &&
       this->Internals->PointVertexCount > 0) ||
      // Point selection renders every vertex as a point sprite; the point
      // pipelines must exist even when no regular point draw happens.
      (selectingPoints && this->Internals->PointVertexCount > 0);

    bool needTrianglePipeline =
      (representation == VTK_SURFACE) &&
      this->Internals->HasTriangles;

    bool needLinePipeline =
      (representation == VTK_SURFACE || representation == VTK_WIREFRAME) &&
      this->Internals->HasLines;

    bool needSurfacePipelines =
      needTrianglePipeline || needLinePipeline;

    // Light uniforms are needed by both the surface and point paths (point
    // fragments are lit identically to surfaces), so create/refresh them once
    // here rather than per-path. The enabled-light count also drives surface
    // pipeline specialization below.
    vtkMetalProfileScope pipelineSetupScope(VTK_METAL_PROFILE_MAPPER_PIPELINE_SETUP);
    vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_MAPPER_PIPELINE_SETUPS, 1);
    this->UpdateLightUniforms((void*)device, ren);

    if (needSurfacePipelines)
    {
      this->EnsurePipelineStates((void*)device, act);
    }

    if (needPointPipelines)
    {
      this->EnsurePointPipelineStates((void*)device);
    }

    // 8C: Ensure all pipeline states are created before render bundle recording.
    // These were previously created lazily inside inline draw code.
    if (representation == VTK_SURFACE &&
        this->Internals->HasEdgeOverlay)
    {
      this->EnsureEdgePipelineState((void*)device);
      if (act->GetProperty()->GetEdgeVisibility() &&
          act->GetProperty()->GetLineWidth() > 1.0f &&
          this->Internals->EdgeTubeSegmentCount > 0)
      {
        const bool edgeLightingDisabled = !act->GetProperty()->GetLighting();
        if (act->GetProperty()->GetLineJoin() == vtkProperty::LineJoinType::MiterJoin)
        {
          this->EnsureMiterJoinLinePipelineState((void*)device, edgeLightingDisabled);
        }
        else
        {
          this->EnsureThickLinePipelineState((void*)device, edgeLightingDisabled);
        }
      }
    }
    if (this->Internals->HasLines && this->Internals->LineIndexBuffer)
    {
      float lw = static_cast<float>(act->GetProperty()->GetLineWidth());
      if (lw > 1.0f)
      {
        auto lj = act->GetProperty()->GetLineJoin();
        const bool lineLightingDisabled = !act->GetProperty()->GetLighting();
        if (lj == vtkProperty::LineJoinType::MiterJoin &&
            this->Internals->MiterJoinLineSegmentCount > 0)
        {
          this->EnsureMiterJoinLinePipelineState((void*)device, lineLightingDisabled);
        }
        else if (this->Internals->ThickLineSegmentCount > 0)
        {
          // Fallback: thick lines for round-cap and all other non-miter joins
          this->EnsureThickLinePipelineState((void*)device, lineLightingDisabled);
        }
      }
    }
    if (renWin->DepthPeelingMode != 0)
    {
      this->EnsurePeelPipelineStates((void*)device);
    }
    if (renWin->OITActive)
    {
      this->EnsureOITPipelineStates((void*)device);
      // Ensure OIT line pipelines when this mapper has line geometry.
      if (this->Internals->HasLines && this->Internals->LineIndexBuffer)
      {
        const bool lineLightingDisabled = !act->GetProperty()->GetLighting();
        auto lineJoin = act->GetProperty()->GetLineJoin();
        // Mirror the availability checks in RebuildRenderBundle: the miter and
        // thick tube pipelines only apply when lineWidth > 1, so 1px lines must
        // route to the standard line OIT pipeline. ThickLineSegmentCount is
        // non-zero for every line batch (it tracks the 1px segment count too),
        // so without the lineWidth guard a 1px wireframe would ensure the thick
        // pipeline here while the draw gate looks for the standard one and
        // skips the lines entirely.
        const float lineWidth = static_cast<float>(act->GetProperty()->GetLineWidth());
        if (lineWidth > 1.0f &&
            lineJoin == vtkProperty::LineJoinType::MiterJoin &&
            this->Internals->MiterJoinLineSegmentCount > 0)
        {
          this->EnsureMiterJoinLineOITPipelineState((void*)device, lineLightingDisabled);
        }
        else if (lineWidth > 1.0f && this->Internals->ThickLineSegmentCount > 0)
        {
          this->EnsureThickLineOITPipelineState((void*)device, lineLightingDisabled);
        }
        else
        {
          this->EnsureLineOITPipelineState((void*)device);
        }
      }
    }

    pipelineSetupScope.Stop();

    // Use the encoder already created by vtkMetalRenderer::DeviceRender().
    // Do NOT create a new render pass, command buffer, or drawable here.
    id<MTLRenderCommandEncoder> encoder =
      (id<MTLRenderCommandEncoder>)renWin->GetCurrentRenderCommandEncoder();
    if (!encoder)
    {
      vtkErrorMacro(<< "No active render command encoder. "
                    << "RenderPiece must be called within DeviceRender.");
      return;
    }

    [encoder setFrontFacingWinding:MTLWindingCounterClockwise];

    vtkMetalCamera* metalCamera = vtkMetalCamera::SafeDownCast(ren->GetActiveCamera());
    if (metalCamera)
    {
      // Camera transforms are cached by vtkMetalRenderer::DeviceRender, which
      // calls ActiveCamera->Render(ren) once per frame before any mapper. The
      // camera Render recomputes the full view/projection/normal matrices, so
      // do not repeat it here per actor (draw-call-bound scenes pay it 1024x).
      if (!this->Internals->SceneUniformBuffer)
      {
        this->Internals->SceneUniformBuffer = [device
          newBufferWithLength:vtkMetalCamera::GetSceneTransformsSize()
                     options:MTLResourceStorageModeShared];
      }
      memcpy([this->Internals->SceneUniformBuffer contents],
             metalCamera->GetCachedSceneTransforms(),
             vtkMetalCamera::GetSceneTransformsSize());

      // Write point size and actor render options into SceneUniforms at known offsets.
      // Layout: ViewMatrix(64) + ProjectionMatrix(64) + NormalMatrix(48) +
      //         ModelMatrix(64) + Viewport(16) + Flags(256) + PointSize(260)
      char* buf = static_cast<char*>([this->Internals->SceneUniformBuffer contents]);

      // The cached camera transforms carry the camera's model matrix (identity).
      // The shader applies scene.modelMatrix to model-space vertices, so store the
      // actor's model-to-world matrix here (transposed like the camera matrices,
      // since Metal indexes matrices column-major).
      //
      // The model/normal matrices are cached per (renderer, actor) and recomputed
      // only when their inputs change (actor matrix / VBO shift-scale for the
      // model matrix, plus the camera view rotation for the normal matrix), so
      // the double-precision math and matrix allocation do not run for every
      // actor on every frame. The camera key cannot be an MTime: the camera is
      // re-rendered every frame and bumps its MTime even when static, so the
      // actual view-rotation floats are compared instead.
      {
        auto* uniforms = this->Internals->GetRendererActorUniforms(ren, act);
        const vtkMTimeType actorMTime = act->GetMTime();
        const double* vshift = this->Internals->VBOShift;
        const double* vscale = this->Internals->VBOScale;

        const bool modelMatHit = (uniforms->ModelMTime == actorMTime &&
          uniforms->VBOShift[0] == vshift[0] && uniforms->VBOShift[1] == vshift[1] &&
          uniforms->VBOShift[2] == vshift[2] && uniforms->VBOScale[0] == vscale[0] &&
          uniforms->VBOScale[1] == vscale[1] && uniforms->VBOScale[2] == vscale[2]);
        if (modelMatHit)
        {
          memcpy(buf + 176, uniforms->ModelMat, sizeof(uniforms->ModelMat));
        }
        else
        {
          vtkNew<vtkMatrix4x4> actorMatrix;
          act->GetModelToWorldMatrix(actorMatrix);

          // When VBO coordinates were shifted/scaled (the positions are baked as
          // (p - shift) * scale), the model matrix must map the baked values back
          // to model space: adjusted = actorMatrix * Translate(shift) * Scale(1/scale).
          // With the shift-scale disabled the extra transform is the identity, so
          // the multiply is unconditional.
          double vboInverse[16];
          vtkMatrix4x4::Identity(vboInverse);
          vboInverse[0] = 1.0 / vscale[0];
          vboInverse[5] = 1.0 / vscale[1];
          vboInverse[10] = 1.0 / vscale[2];
          vboInverse[3] = vshift[0];
          vboInverse[7] = vshift[1];
          vboInverse[11] = vshift[2];
          double adjusted[16];
          vtkMatrix4x4::Multiply4x4(*actorMatrix->Element, vboInverse, adjusted);

          float* modelMat = reinterpret_cast<float*>(buf + 176);
          for (int col = 0; col < 4; ++col)
          {
            for (int row = 0; row < 4; ++row)
            {
              modelMat[col * 4 + row] = static_cast<float>(adjusted[row * 4 + col]);
            }
          }
          memcpy(uniforms->ModelMat, modelMat, sizeof(uniforms->ModelMat));
          uniforms->ModelMTime = actorMTime;
          memcpy(uniforms->VBOShift, vshift, sizeof(uniforms->VBOShift));
          memcpy(uniforms->VBOScale, vscale, sizeof(uniforms->VBOScale));
        }

        // Rebuild the view-space normal matrix from the combined view * model
        // rotation (the camera's cached NormalMatrix only contains the view 3x3).
        // The cached ViewMatrix is stored transposed (Metal indexes matrices
        // column-major), so element (row, col) lives at buf[col * 4 + row].
        const float* viewMat = reinterpret_cast<float*>(buf);
        bool normalMatHit = (uniforms->NormalMTime == actorMTime);
        if (normalMatHit)
        {
          for (int i = 0; i < 9 && normalMatHit; ++i)
          {
            const int r = i / 3;
            const int c = i % 3;
            normalMatHit = (uniforms->NormalViewRot[i] == viewMat[c * 4 + r]);
          }
        }
        if (normalMatHit)
        {
          // The shader reads the 3x3 as a padded (stride-4) float3x3, so
          // scatter the cached 9 contiguous floats into that layout instead of
          // memcpy'ing them contiguously (which would misalign columns 2+).
          float* normalMatBuf = reinterpret_cast<float*>(buf + 128);
          for (int i = 0; i < 3; ++i)
          {
            for (int j = 0; j < 3; ++j)
            {
              normalMatBuf[i * 4 + j] = uniforms->NormalMat[i * 3 + j];
            }
          }
        }
        else
        {
          vtkNew<vtkMatrix4x4> actorMatrix;
          act->GetModelToWorldMatrix(actorMatrix);
          double viewRot[9], modelRot[9], normalMat[9], normalMatInv[9];
          for (int r = 0; r < 3; ++r)
          {
            for (int c = 0; c < 3; ++c)
            {
              viewRot[r * 3 + c] = viewMat[c * 4 + r];
              modelRot[r * 3 + c] = actorMatrix->GetElement(r, c);
            }
          }
          vtkMatrix3x3::Multiply3x3(viewRot, modelRot, normalMat);
          vtkMatrix3x3::Invert(normalMat, normalMatInv);
          float* normalMatBuf = reinterpret_cast<float*>(buf + 128);
          for (int i = 0; i < 3; ++i)
          {
            for (int j = 0; j < 3; ++j)
            {
              normalMatBuf[i * 4 + j] = static_cast<float>(normalMatInv[i * 3 + j]);
            }
          }
          for (int i = 0; i < 9; ++i)
          {
            const int r = i / 3;
            const int c = i % 3;
            uniforms->NormalViewRot[i] = viewMat[c * 4 + r];
            uniforms->NormalMat[i] = normalMatBuf[(r * 4) + c];
          }
          uniforms->NormalMTime = actorMTime;
        }
      }

      // GL's point selection (vtkOpenGLPolyDataMapper::RenderPieceStart +
      // RenderPieceDraw) renders every primitive as a GL_POINTS sprite sized by
      // GetPointPickingPrimitiveSize (6 for triangle primitives) so the selection
      // coverage is dilated beyond the raw silhouette. The shaped point pipeline
      // rasterizes its quads at scene.pointSize, so feed it 6.0 during a
      // point-selection pass; otherwise honor the actor's property point size.
      float ptSize =
        selectingPoints ? 6.0f : static_cast<float>(act->GetProperty()->GetPointSize());
      *reinterpret_cast<float*>(buf + 260) = ptSize;

      // Merge actor render option flags into SceneUniforms flags (offset 256).
      // Bit 0: parallel projection (set by camera)
      // Bit 3: vertex visibility
      // Bit 5: RenderPointsAsSpheres
      // Bit 7: Point2DShape (0=Round, 1=Square)
      // Bit 8: has surface vertex colors (P1-1A/1B)
      // Bit 9: has actor texture
      vtkProperty* prop = act->GetProperty();
      uint32_t flags = *reinterpret_cast<uint32_t*>(buf + 256);
      flags &= ~VTK_METAL_DYNAMIC_ACTOR_FLAG_MASK;

      uint32_t actorFlags = 0;

      if (prop->GetVertexVisibility())
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_VERTEX_VISIBILITY;
      }

      if (prop->GetRenderPointsAsSpheres())
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_SPHERE_POINTS;
      }

      if (static_cast<uint32_t>(prop->GetPoint2DShape()) != 0u)
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_POINT_SHAPE;
      }

      if (this->Internals->HasSurfaceColors)
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_HAS_SURFACE_COLORS;
      }

      if (this->Internals->HasPointColors)
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_HAS_POINT_COLORS;
      }

      if (this->Internals->HasSurfaceAlpha)
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_HAS_SURFACE_ALPHA;
      }

      if (this->Internals->HasScalarLUT)
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_HAS_SCALAR_LUT;
      }

      if (this->Internals->ActorTexture)
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_HAS_ACTOR_TEXTURE;
      }

      if (this->Internals->CellColorCount > 0)
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_HAS_CELL_TEXTURE;
      }

      // Per-primitive cell ids were uploaded for the pick/ID pass: the surface
      // fragment reads them by primitive id so selection reports the exact
      // owning cell even for deduplicated (shared-vertex) geometry.
      if (this->Internals->CellPrimitiveIdCount > 0)
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_USE_PRIMITIVE_CELL_IDS;
      }

      // P2-2A: Match vtkOpenGLPolyDataMapper::GetNeedToRebuildShaders — line
      // primitives are lit only when the input has point normals and the
      // interpolation is not flat, EXCEPT polygon wireframe edges. GL renders
      // those through the PrimitiveTris cellBO (CreateTriangleLineIndexBuffer),
      // so isTrisOrStrips makes them lit regardless of normals. The wireframe
      // edges of a normal-less mesh (e.g. vtkCameraActor's frustum) are
      // therefore lit like triangles; fragment_main_line uses this flag to
      // skip Phong lighting only for the genuinely-unlit 1px line draws.
      bool lineHaveNormals = (input->GetPointData()->GetNormals() != nullptr);
      if (lineHaveNormals)
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_LINES_HAVE_NORMALS;
      }
      bool inputHasTrisOrStrips =
        (input->GetNumberOfPolys() > 0 || input->GetNumberOfStrips() > 0);
      bool isTrisOrStripsLike =
        (prop->GetRepresentation() == VTK_WIREFRAME) && inputHasTrisOrStrips;
      bool lineLighting =
        prop->GetLighting() &&
        (isTrisOrStripsLike ||
         (!isTrisOrStripsLike && prop->GetInterpolation() != VTK_FLAT && lineHaveNormals));
      if (!lineLighting)
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_LINES_UNLIT;
      }

      // P2-2B: Match vtkGLSLModLight::GetBasicLightStats — with property
      // lighting disabled the light complexity is 0, so every surface/point
      // draw emits the flat ambient+diffuse color (gl_FragData[0] =
      // vec4(ambientColor + diffuseColor, opacity)). fragment_main,
      // fragment_main_nodepth, fragment_main_oit, fragment_peel and the point
      // fragments skip Phong when this flag is set.
      if (!prop->GetLighting())
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_LIGHTING_DISABLED;
      }

      // P2-2C: RenderLinesAsTubes — the thick-line fragments switch between
      // flat wide-line shading (GL native glLineWidth) and the fake-tube
      // cylinder normal (GL's real tube geometry) on this flag.
      if (prop->GetRenderLinesAsTubes())
      {
        actorFlags |= VTK_METAL_SCENE_FLAG_LINES_TUBE_SHADING;
      }

      flags |= actorFlags;
      *reinterpret_cast<uint32_t*>(buf + 256) = flags;
    }

    this->UpdateMaterialUniforms((void*)device, act);
    this->UpdateVertexColorUniforms((void*)device, act);
    this->UpdateClipPlaneUniforms((void*)device, act);

    // P1-2: Create fallback edge UV buffer if edge overlay is active but no UVs were built
    if (this->Internals->HasEdgeOverlay &&
        this->Internals->EdgeVertexCount > 0 &&
        !this->Internals->EdgeUVBuffer)
    {
      size_t uvCount = static_cast<size_t>(this->Internals->EdgeVertexCount) * 2;
      id<MTLBuffer> buffer = CreateZeroBuffer(device, uvCount * sizeof(float));
      vtkMetalMRC::AssignConsumed(this->Internals->EdgeUVBuffer, buffer);
    }

    // P1-3: Ensure fallback buffers exist for all shader-required bindings
    this->EnsureRequiredBindingFallbacks((void*)device);

    // Picking IDs: during a selection pass write the prop's per-render index
    // (from the hardware selector); otherwise fall back to overrides/0.
    this->UpdatePickUniforms(ren, act);

    // 8C: Update edge color uniform before bundle recording (per-frame update).
    // UpdateEdgeUniforms runs unconditionally so fragment buffer(4) is always
    // valid for every pipeline built on fragment_main (including line draws).
    this->UpdateEdgeUniforms((void*)device, act);
    if (this->UseLegacyEdgeOverlay && representation == VTK_SURFACE &&
        edgeVisibility &&
        this->Internals->HasEdgeOverlay)
    {
      this->UpdateEdgeColorUniform((void*)device, act);
    }

    // P3-3A: Create thick-line width and miter segment count buffers
    // These are required by the thick-line and miter-join shaders.
    {
      float lw = static_cast<float>(act->GetProperty()->GetLineWidth());
      if (!this->Internals->ThickLineLineWidthBuffer)
      {
        id<MTLBuffer> buffer =
          [device newBufferWithLength:sizeof(float)
                              options:MTLResourceStorageModeShared];
        vtkMetalMRC::AssignConsumed(this->Internals->ThickLineLineWidthBuffer, buffer);
      }
      if (this->Internals->ThickLineLineWidthBuffer)
      {
        memcpy([this->Internals->ThickLineLineWidthBuffer contents], &lw, sizeof(lw));
      }
    }
    {
      uint32_t segCount = static_cast<uint32_t>(this->Internals->MiterJoinLineSegmentCount);
      if (!this->Internals->MiterJoinSegmentCountBuffer)
      {
        id<MTLBuffer> buffer =
          [device newBufferWithLength:sizeof(uint32_t)
                              options:MTLResourceStorageModeShared];
        vtkMetalMRC::AssignConsumed(this->Internals->MiterJoinSegmentCountBuffer, buffer);
      }
      if (this->Internals->MiterJoinSegmentCountBuffer)
      {
        memcpy([this->Internals->MiterJoinSegmentCountBuffer contents], &segCount, sizeof(segCount));
      }
    }

    // 8C: Ensure default texture and sampler exist before bundle recording.
    // These are used as fallbacks when the actor has no texture, and the bundle
    // needs valid objects at recording time.
    if (!this->Internals->DefaultTexture)
    {
      MTLTextureDescriptor* desc = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                   width:1
                                  height:1
                               mipmapped:NO];
      desc.usage = MTLTextureUsageShaderRead;
      desc.storageMode = MTLStorageModeShared;
      this->Internals->DefaultTexture = [device newTextureWithDescriptor:desc];
      unsigned char white[4] = { 255, 255, 255, 255 };
      MTLRegion region = MTLRegionMake2D(0, 0, 1, 1);
      [this->Internals->DefaultTexture replaceRegion:region
                                         mipmapLevel:0
                                           withBytes:white
                                         bytesPerRow:4];
    }
    if (!this->Internals->DefaultSampler)
    {
      MTLSamplerDescriptor* sDesc = [[MTLSamplerDescriptor alloc] init];
      sDesc.minFilter = MTLSamplerMinMagFilterLinear;
      sDesc.magFilter = MTLSamplerMinMagFilterLinear;
      this->Internals->DefaultSampler = [device newSamplerStateWithDescriptor:sDesc];
      [sDesc release];
    }

    // Per-(renderer, actor) uniform buffer copies. The mapper's uniform buffers
    // (scene/camera, material, lights, ...) are single shared buffers updated
    // in place for the current renderer/actor while the draw commands are
    // recorded. Command buffers are committed per renderer and the GPU executes
    // them asynchronously, so without per-(renderer, actor) storage every draw
    // would read the LAST renderer's camera (multi-viewport aspect distortion)
    // or LAST actor's material (shared-mapper color leaks). Each (renderer,
    // actor) renders through its own packed copy, substituted at replay time.
    if (auto* uniforms = this->Internals->GetRendererActorUniforms(ren, act))
    {
      vtkMetalProfileScope uniformsScope(VTK_METAL_PROFILE_MAPPER_UNIFORMS);
      this->Internals->BuildUniformLayout();
      id<MTLBuffer> target = uniforms->BeginFrame(device, this->Internals->UniformRegionBytes,
        (__bridge id<MTLCommandBuffer>)renWin->GetCurrentCommandBuffer());
      char* dst = target ? static_cast<char*>([target contents]) : nullptr;
      auto syncSlot = [&](int slot, id<MTLBuffer> shared) {
        if (!dst || !shared)
        {
          return;
        }
        memcpy(dst + this->Internals->UniformSlotOffsets[slot], [shared contents],
          [shared length]);
      };
      syncSlot(this->Internals->kUniformScene, this->Internals->SceneUniformBuffer);
      syncSlot(this->Internals->kUniformMaterial, this->Internals->MaterialUniformBuffer);
      syncSlot(this->Internals->kUniformLight, this->Internals->LightUniformBuffer);
      syncSlot(this->Internals->kUniformCoincidentOffset, this->Internals->CoincidentOffsetBuffer);
      syncSlot(this->Internals->kUniformEdge, this->Internals->EdgeUniformBuffer);
      if (dst && DebugEdgeEnabled())
      {
        float* ec = reinterpret_cast<float*>(
          dst + this->Internals->UniformSlotOffsets[this->Internals->kUniformEdge]);
        fprintf(stderr, "[DBG] sync edge slot act=%p copy=(%f,%f,%f,%f)\n",
          (void*)act, ec[0], ec[1], ec[2], ec[3]);
      }
      syncSlot(this->Internals->kUniformVertexColor, this->Internals->VertexColorBuffer);
      syncSlot(this->Internals->kUniformClipPlane, this->Internals->ClipPlaneBuffer);
      syncSlot(this->Internals->kUniformPropId, this->Internals->PropIdBuffer);
      syncSlot(this->Internals->kUniformEdgeColor, this->Internals->EdgeColorUniformBuffer);
      syncSlot(this->Internals->kUniformThickLineWidth, this->Internals->ThickLineLineWidthBuffer);
      syncSlot(this->Internals->kUniformMiterJoinSegments, this->Internals->MiterJoinSegmentCountBuffer);
      syncSlot(this->Internals->kUniformEdgeTubeSegments, this->Internals->EdgeTubeSegmentCountBuffer);
    }

    // 8C: Render bundle — check if cached encoder commands can be replayed.
    // Bundle is valid when geometry, representation, edge visibility, line width,
    // MSAA sample count, and depth peeling mode all match the values at bundle creation.
    // When valid, replay cached commands instead of re-encoding all draw calls.
    // Uniform buffers (scene, material, light, etc.) are updated in-place each frame,
    // so replaying the same buffer bindings reads the latest content automatically.
    vtkProperty* prop = act->GetProperty();
    bool vertexVisibility = prop->GetVertexVisibility();
    float pointSize = static_cast<float>(prop->GetPointSize());
    int lineJoin = static_cast<int>(prop->GetLineJoin());
    bool backfaceCulling = prop->GetBackfaceCulling();
    bool frontfaceCulling = prop->GetFrontfaceCulling();
    bool renderPointsAsSpheres = prop->GetRenderPointsAsSpheres();
    int point2DShape = static_cast<int>(prop->GetPoint2DShape());

    bool hasActorTexture = (this->Internals->ActorTexture != nil);
    vtkMTimeType textureMTime = this->Internals->CachedTextureMTime;

    int currentPeelMode = renWin->DepthPeelingMode;
    bool currentOITActive = renWin->OITActive;

    // The surface pipeline's picking-ID output depends on whether a hardware
    // selector is active (selector passes need the RGBA32Uint IDs attachment),
    // so the bundle must be rebuilt when that state flips.
    bool currentSelectorActive = (ren->GetSelector() != nullptr);
    vtkShaderProperty* shaderProperty = act->GetShaderProperty();
    const vtkMTimeType shaderPropertyMTime = shaderProperty ? shaderProperty->GetMTime() : 0;

    bool bundleValid =
        this->Internals->Bundle.Valid &&
        this->Internals->BundleGeometryMTime == this->Internals->CachedInputMTime &&
        this->Internals->BundleRepresentation == representation &&
        this->Internals->BundleEdgeVisibility == edgeVisibility &&
        this->Internals->BundleLineWidth == lineWidth &&
        this->Internals->BundleSampleCount == currentSampleCount &&
        this->Internals->BundlePeelMode == currentPeelMode &&
        this->Internals->BundleOITActive == currentOITActive &&
        this->Internals->BundleTextureMTime == textureMTime &&
        this->Internals->BundleHasActorTexture == hasActorTexture &&
        this->Internals->BundleSelectorActive == currentSelectorActive &&
        this->Internals->BundleSelectingPoints == selectingPoints &&
        this->Internals->BundleVertexVisibility == vertexVisibility &&
        this->Internals->BundlePointSize == pointSize &&
        this->Internals->BundleRenderPointsAsSpheres == renderPointsAsSpheres &&
        this->Internals->BundlePoint2DShape == point2DShape &&
        this->Internals->BundleLineJoin == lineJoin &&
        this->Internals->BundleBackfaceCulling == backfaceCulling &&
        this->Internals->BundleFrontfaceCulling == frontfaceCulling &&
        this->Internals->BundleLighting == act->GetProperty()->GetLighting() &&
        this->Internals->BundleExtraAttributesMTime == extraMTime &&
        this->Internals->BundleBatchOverrideMTime == batchOverrideMTime &&
        this->Internals->BundleSurfaceFeatureMask == this->Internals->SurfaceFeatureMask &&
        this->Internals->BundleSurfaceLightCount == this->Internals->SurfaceLightCount &&
        this->Internals->BundleSurfaceLightType == this->Internals->SurfaceLightType &&
        this->Internals->BundleEffectiveShaderLibrary == this->Internals->EffectiveShaderLibrary &&
        this->Internals->BundleShaderPropertyMTime == shaderPropertyMTime;

    // P1-4: Disable bundle caching during peel passes to avoid stale texture bindings
    const bool allowBundleCaching = (currentPeelMode == 0 && !currentOITActive);

    if (allowBundleCaching && bundleValid)
    {
      vtkMetalProfileScope bundleReplayScope(VTK_METAL_PROFILE_MAPPER_BUNDLE_REPLAY);
      vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_MAPPER_BUNDLE_REPLAYS, 1);
      this->ReplayRenderBundle((void*)encoder, ren, act);
    }
    else
    {
      {
        vtkMetalProfileScope bundleRebuildScope(VTK_METAL_PROFILE_MAPPER_BUNDLE_REBUILD);
        vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_MAPPER_BUNDLE_REBUILDS, 1);
        this->RebuildRenderBundle((void*)encoder, ren, act);
      }
      {
        vtkMetalProfileScope bundleReplayScope(VTK_METAL_PROFILE_MAPPER_BUNDLE_REPLAY);
        vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_MAPPER_BUNDLE_REPLAYS, 1);
        this->ReplayRenderBundle((void*)encoder, ren, act);
      }

      if (!allowBundleCaching)
      {
        this->Internals->Bundle.Valid = false;
      }
    }
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::BuildGeometryBuffers(void* mtlDevice, vtkPolyData* polydata, vtkActor* actor)
{
  if (!polydata || !mtlDevice)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;
  vtkProperty* bprop = actor ? actor->GetProperty() : nullptr;
  int rep = bprop ? bprop->GetRepresentation() : VTK_SURFACE;
  bool edgeVis = bprop ? bprop->GetEdgeVisibility() : false;
  // Single-pass edge pipeline-selection key: edges folded into fragment_main.
  this->Internals->SurfaceUsesIndexedEntry =
    edgeVis && rep == VTK_SURFACE && !this->UseLegacyEdgeOverlay;

  // VBO coordinate shift/scale: positions are baked as (pt - VBOShift) * VBOScale
  // so the float32 buffers keep full relative precision for data far from the
  // origin (mirrors vtkOpenGLVertexBufferObject::UpdateShiftScale). The inverse
  // affine transform is folded into the scene model matrix in RenderPiece, so the
  // values are read here only. When disabled the identity (shift 0, scale 1)
  // leaves the emitted coordinates unchanged.
  const double* vboShift = this->Internals->VBOShift;
  const double* vboScale = this->Internals->VBOScale;

  // The triangle/peel pipelines bake the indexed-entry vertex function. When
  // the key flips at runtime (e.g. the UseLegacyEdgeOverlay A/B switch), the
  // cached pipelines must be invalidated so the rebuild picks the right vertex
  // entry. This is the single point where the key is recomputed each frame,
  // so it is the correct place to release on a flip.
  if (this->Internals->SurfaceUsesIndexedEntry !=
      this->Internals->CachedSurfaceUsesIndexedEntry)
  {
    vtkMetalMRC::ReleaseAndNil(this->Internals->TrianglePipeline);
    for (auto& entry : this->Internals->TriangleSurfacePipelines)
    {
      entry.second.Release();
    }
    this->Internals->TriangleSurfacePipelines.clear();
    vtkMetalMRC::ReleaseAndNil(this->Internals->TriangleInitPeelPipeline);
    vtkMetalMRC::ReleaseAndNil(this->Internals->TrianglePeelPipeline);
    vtkMetalMRC::ReleaseAndNil(this->Internals->TriangleOITPipeline);
    this->Internals->CachedSurfaceUsesIndexedEntry =
      this->Internals->SurfaceUsesIndexedEntry;
  }

  // P1-1B: InterpolateScalarsBeforeMapping — the real fix. With the flag set,
  // the base-class MapScalars routes through MapScalarsToTexture and fills
  // this->ColorCoordinates (per-point float2) + this->ColorTextureMap (the
  // 2-row LUT ramp/NaN image) instead of per-vertex colors. The coords are
  // uploaded as a float2 vertex stream and the LUT image as a 2-row
  // texture — GL's texture(colortexture, colorTCoord) path. See the
  // scalarCoord binding below (buffer(12) / texture(9)).
  bool useScalarLUT = false;

  std::vector<float> positions;
  std::vector<float> normals;
  std::vector<float> surfaceColors;  // P1-1A/1B: float4 per vertex
  std::vector<float> triangleUVs;    // P5-5A: float2 per vertex
  // P1-1B: scalar-texture coloring — float2 per vertex, parallel to positions.
  // Only filled when useScalarLUT is active (InterpolateScalarsBeforeMapping
  // with point scalars that MapScalarsToTexture could map).
  std::vector<float> triangleScalarCoords;
  std::vector<uint32_t> lineIndices;

  // P2-2C: Triangle index buffers — deduplicated vertices + index buffer
  std::vector<uint32_t> triangleIndices;
  std::unordered_map<vtkIdType, uint32_t> triVertexMap;

  // Per-cell color port ("cell texture"): parallel arrays over output triangles
  // (same ordering as triangleIndices / the tessellation connectivity). float4
  // RGBA per triangle for the fragment shader, plus the 1-based cell id per
  // triangle for exact per-pixel picking.
  std::vector<float> cellColors;
  std::vector<uint32_t> cellPrimitiveIds;

  // Single-pass edges: per-triangle-corner boundary flags (parallel to triangleIndices)
  std::vector<uint32_t> triangleEdgeFlags;
  std::vector<float> trianglePos;   // float3[3] corner object positions per corner record

  // Per-point user edge flags (vtkDataSetAttributes::EDGEFLAG). Mirrors
  // vtkOpenGLPolyDataMapper::BuildIBO: only a 1-component vtkUnsignedCharArray
  // is honored. The flag at point p controls the edge from p to the next point
  // in the cell (GL AppendEdgeFlagIndexBuffer / AppendTriangleIndexBuffer), so
  // an edge is drawn only when its starting point's flag is non-zero.
  vtkDataArray* edgeFlagAttr = polydata->GetPointData()->GetAttribute(vtkDataSetAttributes::EDGEFLAG);
  if (edgeFlagAttr &&
    (edgeFlagAttr->GetNumberOfComponents() != 1 || !edgeFlagAttr->IsA("vtkUnsignedCharArray")))
  {
    edgeFlagAttr = nullptr;
  }
  auto pointEdgeFlag = [&](vtkIdType p) -> bool {
    return edgeFlagAttr == nullptr || edgeFlagAttr->GetComponent(p, 0) != 0.0;
  };

  // Host mirror of the kernel's isBoundary: true iff (a,b) is a consecutive polygon pair.
  auto edgeIsBoundary = [&](vtkIdType a, vtkIdType b, vtkIdType npts, const vtkIdType* pts) -> bool {
    for (vtkIdType k = 0; k < npts; ++k)
    {
      vtkIdType x = pts[k];
      vtkIdType y = pts[(k + 1) % npts];
      if ((x == a && y == b) || (x == b && y == a)) return true;
    }
    return false;
  };
  // Bit order (c1c2, c2c0, c0c1): bit0 = edge opposite corner 0, bit1 = corner 1, bit2 = corner 2.
  // An edge is active only when it is a polygon boundary edge AND the user edge
  // flag of its starting corner is set (matches GL's val & mask edge values).
  auto packedEdgeFlags = [&](const vtkIdType tri[3], vtkIdType npts, const vtkIdType* pts) -> uint32_t {
    return ((edgeIsBoundary(tri[1], tri[2], npts, pts) && pointEdgeFlag(tri[1])) ? 1u : 0u)
         | ((edgeIsBoundary(tri[2], tri[0], npts, pts) && pointEdgeFlag(tri[2])) ? 2u : 0u)
         | ((edgeIsBoundary(tri[0], tri[1], npts, pts) && pointEdgeFlag(tri[0])) ? 4u : 0u);
  };

  // P2-2B: Edge geometry for wireframe overlay on surfaces (separate vertex + index buffers)
  std::vector<float> edgePositions;
  std::vector<float> edgeNormals;
  std::vector<float> edgeColors;
  std::vector<float> edgeUVs;              // P1-2: edge overlay UV coordinates (float2 per vertex)
  std::vector<uint32_t> edgeIndices;
  std::unordered_map<vtkIdType, uint32_t> edgeVertexMap;

  // P2-8: per-vertex cell IDs (replaces per-primitive cell ID mapping)
  std::vector<uint32_t> triangleVertexCellIds;
  std::vector<uint32_t> lineVertexCellIds;       // per-vertex, parallel to positions (standard 1px lines, read by vertex_id)
  std::vector<uint32_t> lineSegmentCellIds;      // per-segment (thick/round/miter lines, read by instance_id)
  std::vector<uint32_t> edgeVertexCellIds;
  std::vector<uint32_t> edgeTubeIndices;        // per-polygon closed-loop segment pairs for edge tubes
  std::vector<uint32_t> edgeTubeCellIds;        // per-segment cell id, parallel to edgeTubeIndices/2

  // P10-10A: Extra attribute arrays — parallel to positions (one value per rendered vertex)
  std::unordered_map<std::string, std::vector<float>> extraAttrArrays;
  for (const auto& attr : this->ExtraAttributes)
  {
    extraAttrArrays[attr.first] = std::vector<float>();
  }
  auto emitExtraAttrsForPoint = [&](vtkIdType pointId) {
    for (const auto& attr : this->ExtraAttributes)
    {
      // Each lambda is gated by field association so the point and cell paths
      // never double-emit for the same attribute (which would push one extra
      // zero per vertex and break the positions-parallel invariant).
      if (attr.second.FieldAssociation != vtkDataObject::FIELD_ASSOCIATION_POINTS)
      {
        continue;
      }
      vtkDataArray* da = polydata->GetPointData()->GetArray(attr.second.DataArrayName.c_str());
      if (da && pointId < da->GetNumberOfTuples())
      {
        int numComps = da->GetNumberOfComponents();
        int comp = attr.second.ComponentNumber;
        if (comp < 0)
        {
          double* tuple = da->GetTuple(pointId);
          for (int c = 0; c < numComps; ++c)
          {
            extraAttrArrays[attr.first].push_back(static_cast<float>(tuple[c]));
          }
        }
        else
        {
          extraAttrArrays[attr.first].push_back(
            static_cast<float>(da->GetComponent(pointId, comp)));
        }
      }
      else
      {
        // Zero-fill to stay parallel with positions (missing/OOB point array).
        int effectiveComps = (attr.second.ComponentNumber < 0)
          ? (da ? da->GetNumberOfComponents() : 1) : 1;
        for (int c = 0; c < effectiveComps; ++c)
        {
          extraAttrArrays[attr.first].push_back(0.0f);
        }
      }
    }
  };
  auto emitExtraAttrsForCell = [&](vtkIdType cellId) {
    for (const auto& attr : this->ExtraAttributes)
    {
      if (attr.second.FieldAssociation != vtkDataObject::FIELD_ASSOCIATION_CELLS)
      {
        continue;
      }
      vtkDataArray* da = polydata->GetCellData()->GetArray(attr.second.DataArrayName.c_str());
      if (da && cellId >= 0 && cellId < da->GetNumberOfTuples())
      {
        int numComps = da->GetNumberOfComponents();
        int comp = attr.second.ComponentNumber;
        if (comp < 0)
        {
          double* tuple = da->GetTuple(cellId);
          for (int c = 0; c < numComps; ++c)
          {
            extraAttrArrays[attr.first].push_back(static_cast<float>(tuple[c]));
          }
        }
        else
        {
          extraAttrArrays[attr.first].push_back(
            static_cast<float>(da->GetComponent(cellId, comp)));
        }
      }
      else
      {
        // Zero-fill to stay parallel with positions (missing/OOB cell array).
        int effectiveComps = (attr.second.ComponentNumber < 0)
          ? (da ? da->GetNumberOfComponents() : 1) : 1;
        for (int c = 0; c < effectiveComps; ++c)
        {
          extraAttrArrays[attr.first].push_back(0.0f);
        }
      }
    }
  };

  // P10-10B: Cell-associated extra attributes are per-primitive — a shared
  // vertex cannot carry two different cell values. When any is mapped, force the
  // CPU, non-indexed triangle path and disable GPU tessellation so every
  // rendered vertex is unique and can carry its own cell's value. (CPU line and
  // wireframe paths deduplicate vertices by point ID, so a point shared by two
  // cells carries the first cell's value — inherent to deduplication, and those
  // pipelines do not bind extra-attribute buffers anyway.)
  bool hasCellAssociatedExtraAttrs = false;
  for (const auto& attr : this->ExtraAttributes)
  {
    if (attr.second.FieldAssociation == vtkDataObject::FIELD_ASSOCIATION_CELLS)
    {
      hasCellAssociatedExtraAttrs = true;
      break;
    }
  }

  vtkIdType lineCellOffset = polydata->GetNumberOfVerts();
  vtkIdType polyCellOffset = lineCellOffset + polydata->GetNumberOfLines();

  // Get representation for wireframe/edge handling
  int representation = actor ? actor->GetProperty()->GetRepresentation() : VTK_SURFACE;
  bool edgeVisibility = actor ? actor->GetProperty()->GetEdgeVisibility() : false;

  vtkPointData* pd = polydata->GetPointData();
  vtkDataArray* normalArray = nullptr;
  if (pd->GetNormals())
  {
    normalArray = pd->GetNormals();
  }

  // P5-5A: texture coordinate array
  vtkDataArray* tcoordArray = nullptr;
  if (pd->GetTCoords())
  {
    tcoordArray = pd->GetTCoords();
  }

  // P1-1A/1B: MapScalars early so both triangle and line paths can use the result.
  // When batch color override is active, disable scalar coloring.
  // When InterpolateScalarsBeforeMapping is on (surface representation only, so
  // lines/wireframe/points keep per-vertex colors like GL's !DrawingVertices
  // gate) and the scalars/LUT qualify, the base-class MapScalars routes through
  // MapScalarsToTexture: Colors stays null and this->ColorCoordinates +
  // this->ColorTextureMap are filled for the scalar-texture pipeline (the
  // "real fix"). Otherwise it returns per-vertex colors like GL.
  int cellFlag = 0;
  vtkUnsignedCharArray* mappedColors = nullptr;
  if (actor && !this->Internals->UseBatchColor)
  {
    const bool wantScalarLUT =
      this->InterpolateScalarsBeforeMapping != 0 && rep == VTK_SURFACE;
    // Cleared only for the MapScalars call; restored without Modified() so no
    // spurious geometry rebuild fires every frame.
    const int prevInterpolate = this->InterpolateScalarsBeforeMapping;
    if (!wantScalarLUT && prevInterpolate != 0)
    {
      this->InterpolateScalarsBeforeMapping = 0;
    }
    mappedColors = this->MapScalars(polydata, actor->GetProperty()->GetOpacity(), cellFlag);
    this->InterpolateScalarsBeforeMapping = prevInterpolate;
    if (wantScalarLUT &&
        this->ColorCoordinates != nullptr && this->ColorTextureMap != nullptr)
    {
      useScalarLUT = true;
    }
  }

  // Per-cell color port (the "cell texture"): when scalars are per-cell, the
  // RGBA is resolved per-primitive in the fragment shader via [[primitive_id]]
  // (GL's gl_PrimitiveID + textureC) instead of being baked into every vertex,
  // so the vertex stream stays deduplicated. Enabled only when the geometry can
  // be indexed (see useIndexBuffer below).
  bool useCellTexture = (cellFlag != 0) && (mappedColors != nullptr);

  // Helper to get override color or default actor color
  double actorOpacity = actor ? actor->GetProperty()->GetOpacity() : 1.0;
  auto getOverrideOrDefaultRGBA = [&](float rgba[4])
  {
    if (this->Internals->UseBatchColor)
    {
      rgba[0] = static_cast<float>(this->Internals->BatchColor[0]);
      rgba[1] = static_cast<float>(this->Internals->BatchColor[1]);
      rgba[2] = static_cast<float>(this->Internals->BatchColor[2]);
    }
    else if (actor)
    {
      double c[3];
      actor->GetProperty()->GetColor(c);
      rgba[0] = static_cast<float>(c[0]);
      rgba[1] = static_cast<float>(c[1]);
      rgba[2] = static_cast<float>(c[2]);
    }
    else
    {
      rgba[0] = rgba[1] = rgba[2] = 1.0f;
    }

    if (this->Internals->UseBatchOpacity)
    {
      rgba[3] = static_cast<float>(this->Internals->BatchOpacity);
    }
    else if (this->Internals->UseBatchColor)
    {
      // Color override without explicit opacity override: bake actor opacity
      // because material opacity is forced to 1.0 when batch overrides are active.
      rgba[3] = static_cast<float>(actorOpacity);
    }
    else
    {
      // Non-override default path: let material opacity apply once.
      // Thick-line shaders multiply vertexColor.a by material.opacity,
      // so this must remain 1.0 to avoid double multiplication.
      rgba[3] = 1.0f;
    }

    if (useScalarLUT)
    {
      // Scalar-texture mode: the fragment shader computes
      //   opacity = in.vertexColor.a * lutColor.a
      // matching GL's texture-mapped path (opacityUniform * texColor.a), so the
      // effective actor/block opacity is baked into the vertex alpha here and
      // the material opacity is NOT applied in this mode.
      rgba[3] = this->Internals->UseBatchOpacity
        ? static_cast<float>(this->Internals->BatchOpacity)
        : static_cast<float>(actorOpacity);
    }
  };

  // Helper: emit one vertex color (float4) into surfaceColors, respecting batch overrides.
  // When mappedColors is provided and no batch color override, use it (with optional opacity override).
  // When scalar-texture coloring is active, the color is resolved in the fragment
  // shader from the LUT texture (scalarCoord), so the vertex color only carries
  // the effective opacity in alpha and the scalar texture coordinate is pushed
  // into triangleScalarCoords (parallel to positions) for the vertex stream.
  const float* scalarCoordPtr = useScalarLUT
    ? static_cast<const float*>(this->ColorCoordinates->GetVoidPointer(0))
    : nullptr;
  auto emitSurfaceColor = [&](vtkIdType idx, const unsigned char* colors, vtkIdType colorIdx = -1)
  {
    if (useScalarLUT)
    {
      triangleScalarCoords.push_back(scalarCoordPtr[idx * 2]);
      triangleScalarCoords.push_back(scalarCoordPtr[idx * 2 + 1]);
    }
    if (colorIdx < 0)
    {
      colorIdx = idx;
    }
    if (colors && !this->Internals->UseBatchColor)
    {
      float r = colors[colorIdx * 4] / 255.0f;
      float g = colors[colorIdx * 4 + 1] / 255.0f;
      float b = colors[colorIdx * 4 + 2] / 255.0f;
      float a = colors[colorIdx * 4 + 3] / 255.0f;
      if (this->Internals->UseBatchOpacity)
      {
        a = static_cast<float>(this->Internals->BatchOpacity);
      }
      surfaceColors.push_back(r);
      surfaceColors.push_back(g);
      surfaceColors.push_back(b);
      surfaceColors.push_back(a);
    }
    else
    {
      float rgba[4];
      getOverrideOrDefaultRGBA(rgba);
      surfaceColors.push_back(rgba[0]);
      surfaceColors.push_back(rgba[1]);
      surfaceColors.push_back(rgba[2]);
      surfaceColors.push_back(rgba[3]);
    }
  };

  // Index into mappedColors for a given polydata cell. Per-cell scalars
  // (cellFlag == 1) map one color per cell, but field-data scalars
  // (cellFlag == 2) produce a single color for the whole block (this->Colors
  // holds one tuple per field-array tuple, typically 1). Match GL's
  // BuildCellTextures (vtkOpenGLPolyDataMapper.cxx) which fills every cell
  // with the FieldDataTupleId color; never index past the color array.
  auto mappedColorIndex = [&](vtkIdType cellId) -> vtkIdType
  {
    if (!mappedColors)
    {
      return cellId;
    }
    if (cellFlag == 2)
    {
      const vtkIdType fdt =
        (this->FieldDataTupleId > -1 && this->ScalarMode == VTK_SCALAR_MODE_USE_FIELD_DATA)
        ? this->FieldDataTupleId
        : 0;
      return std::min(fdt, mappedColors->GetNumberOfTuples() - 1);
    }
    return cellId;
  };

  // Per-cell color port: emit one float4 RGBA for an output triangle into
  // cellColors (indexed by primitive id in the fragment shader). Mirrors
  // emitSurfaceColor's batch-override handling.
  auto emitCellColor = [&](vtkIdType idx)
  {
    if (mappedColors && !this->Internals->UseBatchColor)
    {
      const unsigned char* colors = mappedColors->GetPointer(0);
      const vtkIdType ci = mappedColorIndex(idx);
      float r = colors[ci * 4] / 255.0f;
      float g = colors[ci * 4 + 1] / 255.0f;
      float b = colors[ci * 4 + 2] / 255.0f;
      float a = colors[ci * 4 + 3] / 255.0f;
      if (this->Internals->UseBatchOpacity)
      {
        a = static_cast<float>(this->Internals->BatchOpacity);
      }
      cellColors.push_back(r);
      cellColors.push_back(g);
      cellColors.push_back(b);
      cellColors.push_back(a);
    }
    else
    {
      float rgba[4];
      getOverrideOrDefaultRGBA(rgba);
      cellColors.push_back(rgba[0]);
      cellColors.push_back(rgba[1]);
      cellColors.push_back(rgba[2]);
      cellColors.push_back(rgba[3]);
    }
  };

  // ---- P6-6A: GPU Tessellation Path ----
  // When per-point coloring (cellFlag == 0) with data normals, use compute shaders
  // for polygon → triangle fan tessellation, edge array generation, and line segment
  // extraction. Moves fan triangulation off the CPU and produces edge arrays for free.
  // Falls back to CPU for per-cell coloring, computed normals, or small geometries.
  vtkCellArray* polys = polydata->GetPolys();
  // P11-11A: Triangle strips are first-class geometry in OpenGL (a dedicated
  // IBO decomposed on the CPU with strip winding); the GPU tessellation kernel
  // only knows fan triangulation, so fall back to the CPU path (which handles
  // strips below) whenever strips are present.
  vtkCellArray* strips = polydata->GetStrips();
  const bool hasStrips = strips && strips->GetNumberOfCells() > 0;
  // P1-6: the GPU wireframe tessellation replaces the CPU line builder, so
  // explicit Lines would be dropped. Fall back to the CPU path (which builds
  // both the polygon wireframe and the explicit Lines) when both are present.
  vtkCellArray* explicitLines = polydata->GetLines();
  const bool hasExplicitLines = explicitLines && explicitLines->GetNumberOfCells() > 0;
  vtkIdType numPolyPts = polydata->GetNumberOfPoints();
  bool useGPUTess = cellFlag == 0 && normalArray && (numPolyPts > 1000) &&
    !hasCellAssociatedExtraAttrs && !useScalarLUT && !hasStrips &&
    !(representation == VTK_WIREFRAME && hasExplicitLines);
  bool gpuTessUsed = false;

  if (useGPUTess)
  {
    // Shared command buffer for batching all GPU tessellation dispatches
    id<MTLCommandQueue> computeQueue = this->Internals->EnsureComputeQueue(device);
    id<MTLCommandBuffer> computeCmdBuf = [computeQueue commandBuffer];
    computeCmdBuf.label = @"VTK Geometry Tessellation";
    std::vector<id<MTLBuffer>> tempInputBuffers;
    bool encPolygonTess = false;
    bool encEdgeVis = false;
    bool encWireframe = false;
    vtkIdType numTris = 0;
    vtkIdType numEdges = 0;
    id<MTLBuffer> edgeOutBuf = nil, edgeCellIdBuf = nil;
    id<MTLBuffer> wireOutBuf = nil, wireCellIdBuf = nil;

    // Step 2: Build polygon connectivity arrays for triangle tessellation.
    if (representation != VTK_WIREFRAME && representation != VTK_POINTS && polys && polys->GetNumberOfCells() > 0)
    {
      std::vector<uint32_t> polyConn;
      std::vector<uint32_t> polyOff;
      std::vector<uint32_t> polyPrimCounts;
      polyOff.push_back(0);
      numTris = 0;

      vtkIdType npts;
      const vtkIdType* pts;
      polys->InitTraversal();
      while (polys->GetNextCell(npts, pts))
      {
        if (npts >= 3)
        {
          for (vtkIdType i = 0; i < npts; ++i)
          {
            polyConn.push_back(static_cast<uint32_t>(pts[i]));
          }
          polyOff.push_back(polyOff.back() + static_cast<uint32_t>(npts));
          polyPrimCounts.push_back(static_cast<uint32_t>(numTris));
          numTris += (npts - 2);
        }
        else
        {
          // Degenerate cell: contributes no triangles but still needs an
          // offset/primitive-count slot so the kernel's per-cell gid mapping
          // (and the emitted cell ids) stays aligned with the input cells.
          polyOff.push_back(polyOff.back());
          polyPrimCounts.push_back(static_cast<uint32_t>(numTris));
        }
      }
      polyPrimCounts.push_back(static_cast<uint32_t>(numTris));

      if (numTris > 0)
      {
        // Create compute pipeline if needed
        if (!this->Internals->PolygonToTrianglePipeline)
        {
          id<MTLLibrary> library = (__bridge id<MTLLibrary>)
            this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
          if (library)
          {
            id<MTLFunction> func = [library newFunctionWithName:@"polygonToTriangle"];
            if (func)
            {
              NSError* error = nil;
              this->Internals->PolygonToTrianglePipeline =
                [device newComputePipelineStateWithFunction:func error:&error];
              [func release];
            }
          }
        }

        if (this->Internals->PolygonToTrianglePipeline)
        {
          // Upload input buffers
          id<MTLBuffer> connBuf = [device
            newBufferWithBytes:polyConn.data()
                       length:polyConn.size() * sizeof(uint32_t)
                      options:MTLResourceStorageModeShared];
          id<MTLBuffer> offBuf = [device
            newBufferWithBytes:polyOff.data()
                       length:polyOff.size() * sizeof(uint32_t)
                      options:MTLResourceStorageModeShared];
          id<MTLBuffer> primBuf = [device
            newBufferWithBytes:polyPrimCounts.data()
                       length:polyPrimCounts.size() * sizeof(uint32_t)
                      options:MTLResourceStorageModeShared];

          // Allocate output buffers
          id<MTLBuffer> tessConnBuf = [device
            newBufferWithLength:numTris * 3 * sizeof(uint32_t)
                       options:MTLResourceStorageModeShared];
          vtkMetalMRC::AssignConsumed(this->Internals->TessOutputConnectivityBuffer, tessConnBuf);
          id<MTLBuffer> tessEdgeBuf = [device
            newBufferWithLength:numTris * sizeof(float)
                       options:MTLResourceStorageModeShared];
          vtkMetalMRC::AssignConsumed(this->Internals->TessEdgeArrayBuffer, tessEdgeBuf);
          id<MTLBuffer> triCellIdBuf = [device
            newBufferWithLength:numTris * sizeof(uint32_t)
                       options:MTLResourceStorageModeShared];
          vtkMetalMRC::AssignConsumed(this->Internals->TriangleCellIdBuffer, triCellIdBuf);

          // Single-pass edges: per-triangle-corner boundary flags. Only the
          // indexed-entry pipeline reads them, so skip allocation otherwise.
          bool singlePassEdges = this->Internals->SurfaceUsesIndexedEntry;
          if (singlePassEdges)
          {
            id<MTLBuffer> tessFlagBuf = [device
              newBufferWithLength:numTris * 3 * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
            vtkMetalMRC::AssignConsumed(this->Internals->TriangleEdgeFlagBuffer, tessFlagBuf);
          }

          // Upload params uniform
          struct { uint32_t numCells; uint32_t cellIdOffset; uint32_t writeEdgeFlags;
                   uint32_t hasUserEdgeFlags; } tessParams;
          tessParams.numCells = static_cast<uint32_t>(polyOff.size() - 1);
          tessParams.cellIdOffset = static_cast<uint32_t>(polyCellOffset);
          tessParams.writeEdgeFlags = singlePassEdges ? 1u : 0u;
          tessParams.hasUserEdgeFlags = edgeFlagAttr ? 1u : 0u;
          id<MTLBuffer> tessParamsBuf = [device
            newBufferWithBytes:&tessParams
                       length:sizeof(tessParams)
                      options:MTLResourceStorageModeShared];
          vtkMetalMRC::AssignConsumed(this->Internals->TessParamsBuffer, tessParamsBuf);

          // Per-point user edge flags (uint32 0/1) consumed by the kernel when
          // hasUserEdgeFlags is set; only allocated when the attribute exists.
          id<MTLBuffer> edgeFlagBuf = nil;
          if (edgeFlagAttr)
          {
            std::vector<uint32_t> pointFlags(static_cast<size_t>(numPolyPts), 0);
            for (vtkIdType p = 0; p < numPolyPts; ++p)
            {
              pointFlags[static_cast<size_t>(p)] = pointEdgeFlag(p) ? 1u : 0u;
            }
            edgeFlagBuf = [device
              newBufferWithBytes:pointFlags.data()
                          length:pointFlags.size() * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
          }

          // --- Encode polygonToTriangle ---
          {
            id<MTLComputeCommandEncoder> enc = [computeCmdBuf computeCommandEncoder];
            [enc setComputePipelineState:this->Internals->PolygonToTrianglePipeline];
            [enc setBuffer:this->Internals->TessOutputConnectivityBuffer offset:0 atIndex:0];
            [enc setBuffer:this->Internals->TessEdgeArrayBuffer offset:0 atIndex:1];
            [enc setBuffer:this->Internals->TriangleCellIdBuffer offset:0 atIndex:2];
            if (singlePassEdges)
            {
              [enc setBuffer:this->Internals->TriangleEdgeFlagBuffer offset:0 atIndex:7];
            }
            [enc setBuffer:connBuf offset:0 atIndex:3];
            [enc setBuffer:offBuf offset:0 atIndex:4];
            [enc setBuffer:primBuf offset:0 atIndex:5];
            [enc setBuffer:this->Internals->TessParamsBuffer offset:0 atIndex:6];
            if (edgeFlagBuf)
            {
              [enc setBuffer:edgeFlagBuf offset:0 atIndex:8];
            }
            NSUInteger tgMax = this->Internals->PolygonToTrianglePipeline.maxTotalThreadsPerThreadgroup;
            MTLSize grid = MTLSizeMake(tessParams.numCells, 1, 1);
            NSUInteger gW = static_cast<NSUInteger>(tessParams.numCells);
            MTLSize tg = MTLSizeMake(std::min(tgMax, gW), 1, 1);
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            [enc endEncoding];

            tempInputBuffers.push_back(connBuf);
            tempInputBuffers.push_back(offBuf);
            tempInputBuffers.push_back(primBuf);
            if (edgeFlagBuf)
            {
              tempInputBuffers.push_back(edgeFlagBuf);
            }
            encPolygonTess = true;
          }
        }
      }

      // Step 3: Build polygon edge connectivity for edge visibility (legacy overlay only)
      if (edgeVisibility && this->UseLegacyEdgeOverlay)
      {
        std::vector<uint32_t> eConn;
        std::vector<uint32_t> eOff;
        std::vector<uint32_t> ePrimCounts;
        eOff.push_back(0);
        numEdges = 0;

        vtkIdType npts;
        const vtkIdType* pts;
        polys->InitTraversal();
        while (polys->GetNextCell(npts, pts))
        {
          if (npts >= 3)
          {
            for (vtkIdType i = 0; i < npts; ++i)
            {
              eConn.push_back(static_cast<uint32_t>(pts[i]));
            }
            eOff.push_back(eOff.back() + static_cast<uint32_t>(npts));
            ePrimCounts.push_back(static_cast<uint32_t>(numEdges));
            // Count only user-flagged edges so the kernel's primitiveCounts
            // offsets stay consistent with the filtered output.
            for (vtkIdType i = 0; i < npts; ++i)
            {
              if (pointEdgeFlag(pts[i]))
              {
                ++numEdges;
              }
            }
          }
          else
          {
            // Degenerate cell: keep a per-cell slot so gid/cell-id mapping holds.
            eOff.push_back(eOff.back());
            ePrimCounts.push_back(static_cast<uint32_t>(numEdges));
          }
        }
        ePrimCounts.push_back(static_cast<uint32_t>(numEdges));

        if (numEdges > 0)
        {
          if (!this->Internals->PolygonEdgesToLinesPipeline)
          {
            id<MTLLibrary> library = (__bridge id<MTLLibrary>)
              this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
            if (library)
            {
              id<MTLFunction> func = [library newFunctionWithName:@"polygonEdgesToLines"];
              if (func)
              {
                NSError* error = nil;
                this->Internals->PolygonEdgesToLinesPipeline =
                  [device newComputePipelineStateWithFunction:func error:&error];
                [func release];
              }
            }
          }

          if (this->Internals->PolygonEdgesToLinesPipeline)
          {
            id<MTLBuffer> eConnBuf = [device
              newBufferWithBytes:eConn.data()
                         length:eConn.size() * sizeof(uint32_t)
                        options:MTLResourceStorageModeShared];
            id<MTLBuffer> eOffBuf = [device
              newBufferWithBytes:eOff.data()
                         length:eOff.size() * sizeof(uint32_t)
                        options:MTLResourceStorageModeShared];
            id<MTLBuffer> ePrimBuf = [device
              newBufferWithBytes:ePrimCounts.data()
                         length:ePrimCounts.size() * sizeof(uint32_t)
                        options:MTLResourceStorageModeShared];

            edgeOutBuf = [device
              newBufferWithLength:numEdges * 2 * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
            edgeCellIdBuf = [device
              newBufferWithLength:numEdges * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];

            struct { uint32_t numCells; uint32_t cellIdOffset; uint32_t writeEdgeFlags;
                     uint32_t hasUserEdgeFlags; } eParams;
            eParams.numCells = static_cast<uint32_t>(eOff.size() - 1);
            eParams.cellIdOffset = static_cast<uint32_t>(polyCellOffset);
            eParams.writeEdgeFlags = edgeFlagAttr ? 1u : 0u;
            eParams.hasUserEdgeFlags = edgeFlagAttr ? 1u : 0u;
            id<MTLBuffer> eParamsBuf = [device
              newBufferWithBytes:&eParams
                         length:sizeof(eParams)
                        options:MTLResourceStorageModeShared];

            // Per-point user edge flags (uint32 0/1) for polygonEdgesToLines.
            id<MTLBuffer> eEdgeFlagBuf = nil;
            if (edgeFlagAttr)
            {
              std::vector<uint32_t> pointFlags(static_cast<size_t>(numPolyPts), 0);
              for (vtkIdType p = 0; p < numPolyPts; ++p)
              {
                pointFlags[static_cast<size_t>(p)] = pointEdgeFlag(p) ? 1u : 0u;
              }
              eEdgeFlagBuf = [device
                newBufferWithBytes:pointFlags.data()
                            length:pointFlags.size() * sizeof(uint32_t)
                           options:MTLResourceStorageModeShared];
            }

            // --- Encode polygonEdgesToLines (edge visibility) ---
            id<MTLComputeCommandEncoder> enc = [computeCmdBuf computeCommandEncoder];
            [enc setComputePipelineState:this->Internals->PolygonEdgesToLinesPipeline];
            [enc setBuffer:edgeOutBuf offset:0 atIndex:0];
            [enc setBuffer:edgeCellIdBuf offset:0 atIndex:1];
            [enc setBuffer:eConnBuf offset:0 atIndex:2];
            [enc setBuffer:eOffBuf offset:0 atIndex:3];
            [enc setBuffer:ePrimBuf offset:0 atIndex:4];
            [enc setBuffer:eParamsBuf offset:0 atIndex:5];
            if (eEdgeFlagBuf)
            {
              [enc setBuffer:eEdgeFlagBuf offset:0 atIndex:6];
            }
            NSUInteger tgMax = this->Internals->PolygonEdgesToLinesPipeline.maxTotalThreadsPerThreadgroup;
            MTLSize grid = MTLSizeMake(eParams.numCells, 1, 1);
            NSUInteger gW = static_cast<NSUInteger>(eParams.numCells);
            MTLSize tg = MTLSizeMake(std::min(tgMax, gW), 1, 1);
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            [enc endEncoding];

            tempInputBuffers.push_back(eConnBuf);
            tempInputBuffers.push_back(eOffBuf);
            tempInputBuffers.push_back(ePrimBuf);
            tempInputBuffers.push_back(eParamsBuf);
            if (eEdgeFlagBuf)
            {
              tempInputBuffers.push_back(eEdgeFlagBuf);
            }
            encEdgeVis = true;
          }
        }
      }
    }
    else if (representation == VTK_WIREFRAME && polys && polys->GetNumberOfCells() > 0)
    {
      // Wireframe mode: extract polygon edges as line segments via compute
      std::vector<uint32_t> wConn;
      std::vector<uint32_t> wOff;
      std::vector<uint32_t> wPrimCounts;
      wOff.push_back(0);
      numEdges = 0;

      vtkIdType npts;
      const vtkIdType* pts;
      polys->InitTraversal();
      while (polys->GetNextCell(npts, pts))
      {
        if (npts >= 3)
        {
          for (vtkIdType i = 0; i < npts; ++i)
          {
            wConn.push_back(static_cast<uint32_t>(pts[i]));
          }
          wOff.push_back(wOff.back() + static_cast<uint32_t>(npts));
          wPrimCounts.push_back(static_cast<uint32_t>(numEdges));
          // Count only user-flagged edges so the kernel's primitiveCounts
          // offsets stay consistent with the filtered output.
          for (vtkIdType i = 0; i < npts; ++i)
          {
            if (pointEdgeFlag(pts[i]))
            {
              ++numEdges;
            }
          }
        }
        else
        {
          // Degenerate cell: keep a per-cell slot so gid/cell-id mapping holds.
          wOff.push_back(wOff.back());
          wPrimCounts.push_back(static_cast<uint32_t>(numEdges));
        }
      }
      wPrimCounts.push_back(static_cast<uint32_t>(numEdges));

      if (numEdges > 0)
      {
        if (!this->Internals->PolygonEdgesToLinesPipeline)
        {
          id<MTLLibrary> library = (__bridge id<MTLLibrary>)
            this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
          if (library)
          {
            id<MTLFunction> func = [library newFunctionWithName:@"polygonEdgesToLines"];
            if (func)
            {
              NSError* error = nil;
              this->Internals->PolygonEdgesToLinesPipeline =
                [device newComputePipelineStateWithFunction:func error:&error];
              [func release];
            }
          }
        }

        if (this->Internals->PolygonEdgesToLinesPipeline)
        {
          id<MTLBuffer> wConnBuf = [device
            newBufferWithBytes:wConn.data()
                       length:wConn.size() * sizeof(uint32_t)
                      options:MTLResourceStorageModeShared];
          id<MTLBuffer> wOffBuf = [device
            newBufferWithBytes:wOff.data()
                       length:wOff.size() * sizeof(uint32_t)
                      options:MTLResourceStorageModeShared];
          id<MTLBuffer> wPrimBuf = [device
            newBufferWithBytes:wPrimCounts.data()
                       length:wPrimCounts.size() * sizeof(uint32_t)
                      options:MTLResourceStorageModeShared];

          wireOutBuf = [device
            newBufferWithLength:numEdges * 2 * sizeof(uint32_t)
                       options:MTLResourceStorageModeShared];
          wireCellIdBuf = [device
            newBufferWithLength:numEdges * sizeof(uint32_t)
                       options:MTLResourceStorageModeShared];

          struct { uint32_t numCells; uint32_t cellIdOffset; uint32_t writeEdgeFlags;
                   uint32_t hasUserEdgeFlags; } wParams;
          wParams.numCells = static_cast<uint32_t>(wOff.size() - 1);
          wParams.cellIdOffset = static_cast<uint32_t>(polyCellOffset);
          wParams.writeEdgeFlags = edgeFlagAttr ? 1u : 0u;
          wParams.hasUserEdgeFlags = edgeFlagAttr ? 1u : 0u;
          id<MTLBuffer> wParamsBuf = [device
            newBufferWithBytes:&wParams
                       length:sizeof(wParams)
                      options:MTLResourceStorageModeShared];

          // Per-point user edge flags (uint32 0/1) for polygonEdgesToLines.
          id<MTLBuffer> wEdgeFlagBuf = nil;
          if (edgeFlagAttr)
          {
            std::vector<uint32_t> pointFlags(static_cast<size_t>(numPolyPts), 0);
            for (vtkIdType p = 0; p < numPolyPts; ++p)
            {
              pointFlags[static_cast<size_t>(p)] = pointEdgeFlag(p) ? 1u : 0u;
            }
            wEdgeFlagBuf = [device
              newBufferWithBytes:pointFlags.data()
                          length:pointFlags.size() * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
          }

          // --- Encode polygonEdgesToLines (wireframe) ---
          id<MTLComputeCommandEncoder> enc = [computeCmdBuf computeCommandEncoder];
          [enc setComputePipelineState:this->Internals->PolygonEdgesToLinesPipeline];
          [enc setBuffer:wireOutBuf offset:0 atIndex:0];
          [enc setBuffer:wireCellIdBuf offset:0 atIndex:1];
          [enc setBuffer:wConnBuf offset:0 atIndex:2];
          [enc setBuffer:wOffBuf offset:0 atIndex:3];
          [enc setBuffer:wPrimBuf offset:0 atIndex:4];
          [enc setBuffer:wParamsBuf offset:0 atIndex:5];
          if (wEdgeFlagBuf)
          {
            [enc setBuffer:wEdgeFlagBuf offset:0 atIndex:6];
          }
          NSUInteger tgMax = this->Internals->PolygonEdgesToLinesPipeline.maxTotalThreadsPerThreadgroup;
          MTLSize grid = MTLSizeMake(wParams.numCells, 1, 1);
          NSUInteger gW = static_cast<NSUInteger>(wParams.numCells);
          MTLSize tg = MTLSizeMake(std::min(tgMax, gW), 1, 1);
          [enc dispatchThreads:grid threadsPerThreadgroup:tg];
          [enc endEncoding];

          tempInputBuffers.push_back(wConnBuf);
          tempInputBuffers.push_back(wOffBuf);
          tempInputBuffers.push_back(wPrimBuf);
          tempInputBuffers.push_back(wParamsBuf);
          if (wEdgeFlagBuf)
          {
            tempInputBuffers.push_back(wEdgeFlagBuf);
          }
          encWireframe = true;
        }
      }
    }

    // --- Single commit + wait for all encoded dispatches ---
    // A lines-only input (or any input where the tessellation/edge/wireframe
    // dispatches were not encoded) would otherwise commit and wait on an empty
    // command buffer; skip it when nothing was encoded.
    if (encPolygonTess || encEdgeVis || encWireframe)
    {
      [computeCmdBuf commit];
      [computeCmdBuf waitUntilCompleted];
    }

    if (computeCmdBuf.status == MTLCommandBufferStatusCompleted && encPolygonTess)
    {
      // Use compute output as triangle index buffer
      vtkMetalMRC::AssignRetained(
          this->Internals->IndexBuffer,
          this->Internals->TessOutputConnectivityBuffer);
      this->Internals->TriangleVertexCount = numPolyPts;
      this->Internals->TriangleIndexCount = numTris * 3;
      this->Internals->HasTriangles = true;
      this->Internals->TrianglePrimitiveCount = numTris;

      // Expand per-triangle cell IDs to per-point for vertex indexing
      const uint32_t* triCellIds =
          (const uint32_t*)[this->Internals->TriangleCellIdBuffer contents];
      const uint32_t* connData =
          (const uint32_t*)[this->Internals->TessOutputConnectivityBuffer contents];

      // Per-cell color port: build the per-primitive RGBA + exact cell id from
      // the per-triangle cell ids (1-based, polyCellOffset-relative) before
      // TriangleCellIdBuffer is replaced with the per-point expansion below.
      // The exact cell id is emitted unconditionally (per-primitive) so the
      // pick/ID pass reports the owning cell instead of the provoking vertex's
      // first-wins value; the RGBA is only built when cell colors are active.
      cellPrimitiveIds.reserve(static_cast<size_t>(numTris));
      if (useCellTexture)
      {
        cellColors.reserve(static_cast<size_t>(numTris) * 4);
      }
      for (vtkIdType t = 0; t < numTris; ++t)
      {
        if (useCellTexture)
        {
          emitCellColor(static_cast<vtkIdType>(triCellIds[t]) - 1);
        }
        cellPrimitiveIds.push_back(triCellIds[t]);
      }

      std::vector<uint32_t> pointCellIds(numPolyPts, 0);
      std::vector<bool> pointAssigned(numPolyPts, false);
      for (vtkIdType t = 0; t < numTris; ++t)
      {
        uint32_t cid = triCellIds[t];
        for (int v = 0; v < 3; ++v)
        {
          uint32_t ptIdx = connData[t * 3 + v];
          if (ptIdx < (uint32_t)numPolyPts && !pointAssigned[ptIdx])
          {
            pointCellIds[ptIdx] = cid;
            pointAssigned[ptIdx] = true;
          }
        }
      }
      id<MTLBuffer> perPointCellIds = [device
          newBufferWithBytes:pointCellIds.data()
                     length:pointCellIds.size() * sizeof(uint32_t)
                    options:MTLResourceStorageModeShared];
      vtkMetalMRC::AssignConsumed(this->Internals->TriangleCellIdBuffer, perPointCellIds);
      gpuTessUsed = true;
    }

    if (computeCmdBuf.status == MTLCommandBufferStatusCompleted && encEdgeVis)
    {
      vtkMetalMRC::AssignConsumed(this->Internals->EdgeIndexBuffer, edgeOutBuf);

      const uint32_t* segEdgeCellIds = (const uint32_t*)[edgeCellIdBuf contents];
      const uint32_t* edgeConn = (const uint32_t*)[edgeOutBuf contents];
      std::vector<uint32_t> perPointEdgeCellIds(static_cast<size_t>(numPolyPts), 0);
      for (vtkIdType s = 0; s < numEdges; ++s)
      {
        uint32_t cid = segEdgeCellIds[s];
        uint32_t p0 = edgeConn[static_cast<size_t>(s) * 2];
        uint32_t p1 = edgeConn[static_cast<size_t>(s) * 2 + 1];
        if (p0 < (uint32_t)numPolyPts) perPointEdgeCellIds[p0] = cid;
        if (p1 < (uint32_t)numPolyPts) perPointEdgeCellIds[p1] = cid;
      }
      id<MTLBuffer> perPointEdgeBuf = [device
        newBufferWithBytes:perPointEdgeCellIds.data()
                    length:perPointEdgeCellIds.size() * sizeof(uint32_t)
                   options:MTLResourceStorageModeShared];
      vtkMetalMRC::AssignConsumed(this->Internals->EdgeCellIdBuffer, perPointEdgeBuf);
      [edgeCellIdBuf release];

      this->Internals->EdgeIndexCount = numEdges * 2;
      this->Internals->EdgeVertexCount = numPolyPts;
      this->Internals->HasEdgeOverlay = true;
    }

    if (computeCmdBuf.status == MTLCommandBufferStatusCompleted && encWireframe)
    {
      vtkMetalMRC::AssignConsumed(this->Internals->LineIndexBuffer, wireOutBuf);

      const uint32_t* segCellIds = (const uint32_t*)[wireCellIdBuf contents];
      vtkMetalMRC::AssignConsumed(this->Internals->LineSegmentCellIdBuffer, wireCellIdBuf);

      const uint32_t* wireConn = (const uint32_t*)[this->Internals->LineIndexBuffer contents];
      std::vector<uint32_t> perPointLineCellIds(static_cast<size_t>(numPolyPts), 0);
      for (vtkIdType s = 0; s < numEdges; ++s)
      {
        uint32_t cid = segCellIds[s];
        uint32_t p0 = wireConn[static_cast<size_t>(s) * 2];
        uint32_t p1 = wireConn[static_cast<size_t>(s) * 2 + 1];
        if (p0 < (uint32_t)numPolyPts) perPointLineCellIds[p0] = cid;
        if (p1 < (uint32_t)numPolyPts) perPointLineCellIds[p1] = cid;
      }
      id<MTLBuffer> perPointBuf = [device
        newBufferWithBytes:perPointLineCellIds.data()
                    length:perPointLineCellIds.size() * sizeof(uint32_t)
                   options:MTLResourceStorageModeShared];
      vtkMetalMRC::AssignConsumed(this->Internals->LineCellIdBuffer, perPointBuf);

      this->Internals->LineIndexCount = numEdges * 2;
      this->Internals->HasLines = true;
      this->Internals->LinePrimitiveCount = numEdges;
      this->Internals->ThickLineSegmentCount = numEdges;
      this->Internals->RoundCapLineSegmentCount = numEdges;
      this->Internals->MiterJoinLineSegmentCount = numEdges;
      this->Internals->TriangleVertexCount = 0;
      this->Internals->TriangleIndexCount = 0;
      this->Internals->HasTriangles = false;
      gpuTessUsed = true;
    }

    else if (computeCmdBuf.status != MTLCommandBufferStatusCompleted)
    {
      // One or more dispatches failed — release outputs that were never consumed
      if (encPolygonTess) { /* Internals already owns TessOutputConnectivityBuffer etc */ }
      if (encEdgeVis) { [edgeOutBuf release]; [edgeCellIdBuf release]; }
      if (encWireframe) { [wireOutBuf release]; [wireCellIdBuf release]; }
    }

    // Release all temporary input buffers after GPU work is complete
    for (id<MTLBuffer> buf : tempInputBuffers)
    {
      [buf release];
    }

  }

  // Step 4: Build line connectivity for polyline → line segment conversion.
  // Only needed when the surface was actually tessellated on the GPU: in that
  // case the CPU surface builder below is skipped, so explicit Lines must be
  // extracted here. Otherwise gpuTessUsed ends up false and the CPU builder
  // below re-derives (and overwrites) the same line buffers, so running this
  // GPU pass would be wasted work plus an extra commit/wait.
  {
    vtkCellArray* lines = polydata->GetLines();
    if (representation != VTK_POINTS &&
        !hasCellAssociatedExtraAttrs &&
        this->Internals->HasTriangles &&
        (!gpuTessUsed || (representation == VTK_SURFACE && !this->Internals->HasLines)))
    {
      if (lines && lines->GetNumberOfCells() > 0 && cellFlag == 0)
      {
        std::vector<uint32_t> lConn;
        std::vector<uint32_t> lOff;
        std::vector<uint32_t> lPrimCounts;
        lOff.push_back(0);
        vtkIdType numLineSegs = 0;

        vtkIdType npts;
        const vtkIdType* pts;
        lines->InitTraversal();
        while (lines->GetNextCell(npts, pts))
        {
          if (npts >= 2)
          {
            for (vtkIdType i = 0; i < npts; ++i)
            {
              lConn.push_back(static_cast<uint32_t>(pts[i]));
            }
            lOff.push_back(lOff.back() + static_cast<uint32_t>(npts));
            lPrimCounts.push_back(static_cast<uint32_t>(numLineSegs));
            numLineSegs += (npts - 1);
          }
          else
          {
            // Degenerate cell: keep a per-cell slot so gid/cell-id mapping holds.
            lOff.push_back(lOff.back());
            lPrimCounts.push_back(static_cast<uint32_t>(numLineSegs));
          }
        }
        lPrimCounts.push_back(static_cast<uint32_t>(numLineSegs));

        if (numLineSegs > 0)
        {
          if (!this->Internals->PolyLineToLinePipeline)
          {
            id<MTLLibrary> library = (__bridge id<MTLLibrary>)
              this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
            if (library)
            {
              id<MTLFunction> func = [library newFunctionWithName:@"polyLineToLine"];
              if (func)
              {
                NSError* error = nil;
                this->Internals->PolyLineToLinePipeline =
                  [device newComputePipelineStateWithFunction:func error:&error];
                [func release];
              }
            }
          }

          if (this->Internals->PolyLineToLinePipeline)
          {
            id<MTLBuffer> lConnBuf = [device
              newBufferWithBytes:lConn.data()
                         length:lConn.size() * sizeof(uint32_t)
                        options:MTLResourceStorageModeShared];
            id<MTLBuffer> lOffBuf = [device
              newBufferWithBytes:lOff.data()
                         length:lOff.size() * sizeof(uint32_t)
                        options:MTLResourceStorageModeShared];
            id<MTLBuffer> lPrimBuf = [device
              newBufferWithBytes:lPrimCounts.data()
                         length:lPrimCounts.size() * sizeof(uint32_t)
                        options:MTLResourceStorageModeShared];

            id<MTLBuffer> lineOutBuf = [device
              newBufferWithLength:numLineSegs * 2 * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
            id<MTLBuffer> lineCellIdBuf = [device
              newBufferWithLength:numLineSegs * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];

            struct { uint32_t numCells; uint32_t cellIdOffset; uint32_t writeEdgeFlags;
                     uint32_t hasUserEdgeFlags; } lParams;
            lParams.numCells = static_cast<uint32_t>(lOff.size() - 1);
            lParams.cellIdOffset = static_cast<uint32_t>(lineCellOffset);
            lParams.writeEdgeFlags = 0u;
            lParams.hasUserEdgeFlags = 0u;
            id<MTLBuffer> lParamsBuf = [device
              newBufferWithBytes:&lParams
                         length:sizeof(lParams)
                        options:MTLResourceStorageModeShared];

            id<MTLCommandQueue> lineQueue = this->Internals->EnsureComputeQueue(device);
            id<MTLCommandBuffer> lineCmdBuf = [lineQueue commandBuffer];
            lineCmdBuf.label = @"VTK Line Extraction";

            id<MTLComputeCommandEncoder> enc = [lineCmdBuf computeCommandEncoder];
            [enc setComputePipelineState:this->Internals->PolyLineToLinePipeline];
            [enc setBuffer:lineOutBuf offset:0 atIndex:0];
            [enc setBuffer:lineCellIdBuf offset:0 atIndex:1];
            [enc setBuffer:lConnBuf offset:0 atIndex:2];
            [enc setBuffer:lOffBuf offset:0 atIndex:3];
            [enc setBuffer:lPrimBuf offset:0 atIndex:4];
            [enc setBuffer:lParamsBuf offset:0 atIndex:5];
            NSUInteger tgMax = this->Internals->PolyLineToLinePipeline.maxTotalThreadsPerThreadgroup;
            MTLSize grid = MTLSizeMake(lParams.numCells, 1, 1);
            NSUInteger gW = static_cast<NSUInteger>(lParams.numCells);
            MTLSize tg = MTLSizeMake(std::min(tgMax, gW), 1, 1);
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            [enc endEncoding];

            [lineCmdBuf commit];
            [lineCmdBuf waitUntilCompleted];

            if (lineCmdBuf.status == MTLCommandBufferStatusCompleted)
            {
              if (!this->Internals->HasLines)
              {
                vtkMetalMRC::AssignConsumed(this->Internals->LineIndexBuffer, lineOutBuf);

                const uint32_t* segCellIds = (const uint32_t*)[lineCellIdBuf contents];
                vtkMetalMRC::AssignConsumed(this->Internals->LineSegmentCellIdBuffer, lineCellIdBuf);

                const uint32_t* lineConn =
                  (const uint32_t*)[this->Internals->LineIndexBuffer contents];
                std::vector<uint32_t> perPointLineCellIds(
                  static_cast<size_t>(numPolyPts), 0);
                for (vtkIdType s = 0; s < numLineSegs; ++s)
                {
                  uint32_t cid = segCellIds[s];
                  uint32_t p0 = lineConn[static_cast<size_t>(s) * 2];
                  uint32_t p1 = lineConn[static_cast<size_t>(s) * 2 + 1];
                  if (p0 < (uint32_t)numPolyPts) perPointLineCellIds[p0] = cid;
                  if (p1 < (uint32_t)numPolyPts) perPointLineCellIds[p1] = cid;
                }
                id<MTLBuffer> perPointBuf = [device
                  newBufferWithBytes:perPointLineCellIds.data()
                              length:perPointLineCellIds.size() * sizeof(uint32_t)
                             options:MTLResourceStorageModeShared];
                vtkMetalMRC::AssignConsumed(this->Internals->LineCellIdBuffer, perPointBuf);

                this->Internals->LineIndexCount = numLineSegs * 2;
                this->Internals->HasLines = true;
                this->Internals->LinePrimitiveCount = numLineSegs;
                this->Internals->ThickLineSegmentCount = numLineSegs;
                this->Internals->RoundCapLineSegmentCount = numLineSegs;
                this->Internals->MiterJoinLineSegmentCount = numLineSegs;
                // Line extraction alone must not switch the vertex buffers to
                // the per-point GPU-tessellated layout: the surface is still
                // built on the CPU when the polygon tessellation did not run
                // (small geometries, missing normals). Only keep the GPU layout
                // when the surface was actually tessellated on the GPU
                // (HasTriangles) — otherwise the CPU surface builder below
                // would be skipped and the surface would not render.
                gpuTessUsed = this->Internals->HasTriangles;
              }
              else
              {
                [lineOutBuf release];
                [lineCellIdBuf release];
              }
            }
            else
            {
              [lineOutBuf release];
              [lineCellIdBuf release];
            }

            [lConnBuf release];
            [lOffBuf release];
            [lPrimBuf release];
            [lParamsBuf release];
          }
        }
      }
    }
  }

  // Build per-point vertex data from GPU tessellation outputs.
  // Moved outside if(useGPUTess) so this block runs even when Step 4
  // (line extraction) is the one that set gpuTessUsed = true.
  if (gpuTessUsed)
  {
    positions.reserve(numPolyPts * 3);
    surfaceColors.reserve(numPolyPts * 4);
    triangleUVs.reserve(numPolyPts * 2);
    if (normalArray)
    {
      normals.reserve(numPolyPts * 3);
    }
    if (useScalarLUT)
    {
      triangleScalarCoords.reserve(numPolyPts * 2);
    }

    for (vtkIdType i = 0; i < numPolyPts; ++i)
    {
      double pt[3];
      polydata->GetPoint(i, pt);
      positions.push_back(static_cast<float>((pt[0] - vboShift[0]) * vboScale[0]));
      positions.push_back(static_cast<float>((pt[1] - vboShift[1]) * vboScale[1]));
      positions.push_back(static_cast<float>((pt[2] - vboShift[2]) * vboScale[2]));

      if (normalArray)
      {
        double n[3];
        GetTuple3(normalArray, i, n);
        normals.push_back(static_cast<float>(n[0]));
        normals.push_back(static_cast<float>(n[1]));
        normals.push_back(static_cast<float>(n[2]));
      }

      if (mappedColors && cellFlag == 0)
      {
        emitSurfaceColor(i, mappedColors->GetPointer(0));
      }
      else
      {
        emitSurfaceColor(i, nullptr);
      }

      if (tcoordArray && tcoordArray->GetNumberOfTuples() > i)
      {
        double uv[3];
        GetTuple3(tcoordArray, i, uv);
        triangleUVs.push_back(static_cast<float>(uv[0]));
        triangleUVs.push_back(static_cast<float>(uv[1]));
      }
      else
      {
        triangleUVs.push_back(0.0f);
        triangleUVs.push_back(0.0f);
      }
      emitExtraAttrsForPoint(i);
    }
  }

  // Single-pass edges (GPU tessellation path): build the per-triangle-corner
  // corner-position records from the compute connectivity + point positions.
  if (this->Internals->SurfaceUsesIndexedEntry &&
      gpuTessUsed && this->Internals->TessOutputConnectivityBuffer &&
      this->Internals->TrianglePrimitiveCount > 0 && !positions.empty())
  {
    const uint32_t* conn = static_cast<const uint32_t*>(
        [this->Internals->TessOutputConnectivityBuffer contents]);
    vtkIdType numT = this->Internals->TrianglePrimitiveCount;
    std::vector<float> triPos;
    triPos.reserve(static_cast<size_t>(numT) * 27);
    for (vtkIdType t = 0; t < numT; ++t)
    {
      uint32_t c[3] = { conn[t * 3 + 0], conn[t * 3 + 1], conn[t * 3 + 2] };
      for (int r = 0; r < 3; ++r)
      {
        for (int k = 0; k < 3; ++k)
        {
          triPos.push_back(positions[c[k] * 3 + 0]);
          triPos.push_back(positions[c[k] * 3 + 1]);
          triPos.push_back(positions[c[k] * 3 + 2]);
        }
      }
    }
    id<MTLBuffer> posBuf = [device
      newBufferWithBytes:triPos.data()
                 length:triPos.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->TrianglePosBuffer, posBuf);
  }

  vtkIdType polyCellIdx = polyCellOffset;
  // Helper for emitting per-vertex wireframe colors with batch override support.
  // Defined here so it is available throughout the CPU geometry build.
  auto emitWireframeColor = [&](vtkIdType pointId, vtkIdType cellId)
  {
    const unsigned char* rgba = mappedColors ? mappedColors->GetPointer(0) : nullptr;
    vtkIdType idx = (cellFlag == 0) ? pointId : mappedColorIndex(cellId);
    if (rgba && !this->Internals->UseBatchColor)
    {
      float a = rgba[idx * 4 + 3] / 255.0f;
      if (this->Internals->UseBatchOpacity)
        a = static_cast<float>(this->Internals->BatchOpacity);
      surfaceColors.push_back(rgba[idx * 4] / 255.0f);
      surfaceColors.push_back(rgba[idx * 4 + 1] / 255.0f);
      surfaceColors.push_back(rgba[idx * 4 + 2] / 255.0f);
      surfaceColors.push_back(a);
    }
    else
    {
      float defRGBA[4];
      getOverrideOrDefaultRGBA(defRGBA);
      surfaceColors.push_back(defRGBA[0]);
      surfaceColors.push_back(defRGBA[1]);
      surfaceColors.push_back(defRGBA[2]);
      surfaceColors.push_back(defRGBA[3]);
    }
  };

  if (!gpuTessUsed && representation != VTK_POINTS)
  {
  // P2-2A: Vertex deduplication map for wireframe polygon edges
  std::unordered_map<vtkIdType, uint32_t> wireVertexMap;
  // Whether the surface triangle stream can be deduplicated by point id (see
  // the P2-2C discussion below; constant for the whole build).
  bool useIndexBuffer = normalArray && !hasCellAssociatedExtraAttrs &&
    (cellFlag == 0 || mappedColors == nullptr || useCellTexture);

  // Helper: add a wireframe vertex (deduplicated by point id), mirroring the
  // polygon wireframe code. Polygons and triangle strips both route through
  // this (P11-11A).
  auto addWireframeVertex = [&](vtkIdType v, vtkIdType cellId) -> uint32_t
  {
    auto it = wireVertexMap.find(v);
    if (it != wireVertexMap.end())
    {
      return it->second;
    }
    uint32_t idx = static_cast<uint32_t>(positions.size() / 3);
    wireVertexMap[v] = idx;

    double p[3];
    polydata->GetPoint(v, p);
    positions.push_back(static_cast<float>((p[0] - vboShift[0]) * vboScale[0]));
    positions.push_back(static_cast<float>((p[1] - vboShift[1]) * vboScale[1]));
    positions.push_back(static_cast<float>((p[2] - vboShift[2]) * vboScale[2]));
    if (normalArray)
    {
      double n[3];
      GetTuple3(normalArray, v, n);
      normals.push_back(static_cast<float>(n[0]));
      normals.push_back(static_cast<float>(n[1]));
      normals.push_back(static_cast<float>(n[2]));
    }
    // P5-5A: UV for wireframe vertex
    if (tcoordArray && tcoordArray->GetNumberOfTuples() > v)
    {
      double uv[3];
      GetTuple3(tcoordArray, v, uv);
      triangleUVs.push_back(static_cast<float>(uv[0]));
      triangleUVs.push_back(static_cast<float>(uv[1]));
    }
    else
    {
      triangleUVs.push_back(0.0f);
      triangleUVs.push_back(0.0f);
    }
    emitWireframeColor(v, cellId);
    emitExtraAttrsForPoint(v);
    emitExtraAttrsForCell(cellId);
    lineVertexCellIds.push_back(static_cast<uint32_t>(cellId) + 1u);
    return idx;
  };

  // Helper: emit a line segment between two wireframe vertices.
  auto emitLineSegment = [&](vtkIdType v0, vtkIdType v1, vtkIdType cellId)
  {
    uint32_t idx0 = addWireframeVertex(v0, cellId);
    uint32_t idx1 = addWireframeVertex(v1, cellId);
    lineIndices.push_back(idx0);
    lineIndices.push_back(idx1);
    lineSegmentCellIds.push_back(static_cast<uint32_t>(cellId) + 1u);
  };

  // Helper: extract a polygon or triangle-strip as line segments (wireframe).
  // Polygons emit their closed boundary loop; strips use the GL
  // AppendStripIndexBuffer(wireframe=true) pattern — (v0,v1) followed by the
  // two outer edges of each constituent triangle. When a user edge-flag
  // attribute is present, a polygon edge is emitted only when the flag of its
  // starting point is set (matching GL's AppendEdgeFlagIndexBuffer; strips
  // ignore edge flags like GL).
  auto emitWireframeCell = [&](bool isStrip, vtkIdType npts, const vtkIdType* pts, vtkIdType cellId)
  {
    if (isStrip)
    {
      emitLineSegment(pts[0], pts[1], cellId);
      for (vtkIdType j = 0; j < npts - 2; ++j)
      {
        emitLineSegment(pts[j], pts[j + 2], cellId);
        emitLineSegment(pts[j + 1], pts[j + 2], cellId);
      }
    }
    else
    {
      for (vtkIdType i = 0; i < npts; ++i)
      {
        if (pointEdgeFlag(pts[i]))
        {
          emitLineSegment(pts[i], pts[(i + 1) % npts], cellId);
        }
      }
    }
  };

  // Helper: emit one surface triangle (indexed or non-indexed). Shared by the
  // polygon fan path and the triangle-strip decomposition path (P11-11A).
  // `packed` carries the per-corner boundary flags for the single-pass edge
  // pipeline (0 when edges are inactive); the caller derives it from the
  // owning cell's topology (polygon consecutive edges vs strip structure).
  auto emitSurfaceTriangle = [&](const vtkIdType tri[3], vtkIdType cellId, uint32_t packed)
  {
    bool singlePassEdges = this->Internals->SurfaceUsesIndexedEntry;

    if (useIndexBuffer)
    {
      // Single-pass edges: per-corner records carry the 3 corner object
      // positions (identical for all 3 corners) so the vertex shader can
      // build the triangle's window-space edge equations.
      if (singlePassEdges)
      {
        double triPt[3][3];
        for (int j = 0; j < 3; ++j) polydata->GetPoint(tri[j], triPt[j]);
        for (int r = 0; r < 3; ++r)
        {
          for (int j = 0; j < 3; ++j)
          {
            trianglePos.push_back(
              static_cast<float>((triPt[j][0] - vboShift[0]) * vboScale[0]));
            trianglePos.push_back(
              static_cast<float>((triPt[j][1] - vboShift[1]) * vboScale[1]));
            trianglePos.push_back(
              static_cast<float>((triPt[j][2] - vboShift[2]) * vboScale[2]));
          }
        }
      }
      // Indexed path: deduplicate vertices by point ID
      for (int j = 0; j < 3; ++j)
      {
        auto it = triVertexMap.find(tri[j]);
        if (it != triVertexMap.end())
        {
          triangleIndices.push_back(it->second);
          if (singlePassEdges) triangleEdgeFlags.push_back(packed);
          // No cellId push, no emitExtraAttrsForPoint — vertex already exists
        }
        else
        {
          uint32_t vidx = static_cast<uint32_t>(positions.size() / 3);
          triVertexMap[tri[j]] = vidx;
          triangleIndices.push_back(vidx);
          if (singlePassEdges) triangleEdgeFlags.push_back(packed);
          triangleVertexCellIds.push_back(static_cast<uint32_t>(cellId) + 1u);

          double pt[3];
          polydata->GetPoint(tri[j], pt);
          positions.push_back(static_cast<float>((pt[0] - vboShift[0]) * vboScale[0]));
          positions.push_back(static_cast<float>((pt[1] - vboShift[1]) * vboScale[1]));
          positions.push_back(static_cast<float>((pt[2] - vboShift[2]) * vboScale[2]));

          // useIndexBuffer requires normalArray, so it's always non-null here
          double nn[3];
          GetTuple3(normalArray, tri[j], nn);
          normals.push_back(static_cast<float>(nn[0]));
          normals.push_back(static_cast<float>(nn[1]));
          normals.push_back(static_cast<float>(nn[2]));

          // P1-1A: per-vertex color — point scalar mapping only. Per-cell
          // colors are emitted once per triangle below (cell-texture port).
          emitSurfaceColor(tri[j],
            (mappedColors && cellFlag == 0) ? mappedColors->GetPointer(0) : nullptr);

          // P5-5A: texture coordinates for indexed triangle vertex
          if (tcoordArray && tcoordArray->GetNumberOfTuples() > tri[j])
          {
            double uv[3];
            GetTuple3(tcoordArray, tri[j], uv);
            triangleUVs.push_back(static_cast<float>(uv[0]));
            triangleUVs.push_back(static_cast<float>(uv[1]));
          }
          else
          {
            triangleUVs.push_back(0.0f);
            triangleUVs.push_back(0.0f);
          }
          emitExtraAttrsForPoint(tri[j]);
        }
      }
      // Per-cell color port: one RGBA per output triangle (when cell
      // colors are active), parallel to the 3 indices just emitted. The
      // exact cell id is emitted unconditionally per-primitive so the
      // pick/ID pass reports the owning cell instead of the provoking
      // vertex's first-wins value (shared-vertex geometry).
      if (useCellTexture)
      {
        emitCellColor(cellId);
      }
      cellPrimitiveIds.push_back(static_cast<uint32_t>(cellId) + 1u);
    }
    else
    {
      // Non-indexed path: emit 3 unique vertices per triangle (cell coloring)
      double p[3][3];
      for (int j = 0; j < 3; ++j)
      {
        polydata->GetPoint(tri[j], p[j]);
      }

      // Compute face normal once (used when normalArray is null)
      float faceNormal[3] = { 0.0f, 1.0f, 0.0f };
      if (!normalArray)
      {
        float e1[3] = { (float)(p[1][0] - p[0][0]), (float)(p[1][1] - p[0][1]), (float)(p[1][2] - p[0][2]) };
        float e2[3] = { (float)(p[2][0] - p[0][0]), (float)(p[2][1] - p[0][1]), (float)(p[2][2] - p[0][2]) };
        float ne1 = std::hypot(e1[0], e1[1], e1[2]);
        float ne2 = std::hypot(e2[0], e2[1], e2[2]);
        if (ne1 > 1e-8f && ne2 > 1e-8f)
        {
          e1[0] /= ne1; e1[1] /= ne1; e1[2] /= ne1;
          e2[0] /= ne2; e2[1] /= ne2; e2[2] /= ne2;
        }
        float fn[3] = { 0.0f, 1.0f, 0.0f };
        fn[0] = e1[1] * e2[2] - e1[2] * e2[1];
        fn[1] = e1[2] * e2[0] - e1[0] * e2[2];
        fn[2] = e1[0] * e2[1] - e1[1] * e2[0];
        float normalLength = std::hypot(fn[0], fn[1], fn[2]);
        if (normalLength > 1e-8f) { fn[0] /= normalLength; fn[1] /= normalLength; fn[2] /= normalLength; }
        faceNormal[0] = fn[0]; faceNormal[1] = fn[1]; faceNormal[2] = fn[2];
      }

      for (int j = 0; j < 3; ++j)
      {
        if (singlePassEdges)
        {
          triangleEdgeFlags.push_back(packed);

          // Single-pass edges: per-corner records carry the 3 corner object
          // positions (identical for all 3 corners).
          for (int r = 0; r < 3; ++r)
          {
            trianglePos.push_back(static_cast<float>((p[r][0] - vboShift[0]) * vboScale[0]));
            trianglePos.push_back(static_cast<float>((p[r][1] - vboShift[1]) * vboScale[1]));
            trianglePos.push_back(static_cast<float>((p[r][2] - vboShift[2]) * vboScale[2]));
          }
        }

        positions.push_back(static_cast<float>((p[j][0] - vboShift[0]) * vboScale[0]));
        positions.push_back(static_cast<float>((p[j][1] - vboShift[1]) * vboScale[1]));
        positions.push_back(static_cast<float>((p[j][2] - vboShift[2]) * vboScale[2]));

        // P2-2: Per-vertex normals (use each vertex's own normal when available)
        if (normalArray)
        {
          double nn[3];
          GetTuple3(normalArray, tri[j], nn);
          normals.push_back(static_cast<float>(nn[0]));
          normals.push_back(static_cast<float>(nn[1]));
          normals.push_back(static_cast<float>(nn[2]));
        }
        else
        {
          normals.push_back(faceNormal[0]);
          normals.push_back(faceNormal[1]);
          normals.push_back(faceNormal[2]);
        }

        // P1-1A/1B: per-vertex color — point index for per-point coloring
        // (cellFlag == 0), cell index for per-cell coloring.
        emitSurfaceColor((cellFlag == 0) ? tri[j] : cellId,
          mappedColors ? mappedColors->GetPointer(0) : nullptr,
          (cellFlag == 0) ? tri[j] : mappedColorIndex(cellId));

        // P5-5A: texture coordinates for non-indexed triangle vertex
        if (tcoordArray && tcoordArray->GetNumberOfTuples() > tri[j])
        {
          double uv[3];
          GetTuple3(tcoordArray, tri[j], uv);
          triangleUVs.push_back(static_cast<float>(uv[0]));
          triangleUVs.push_back(static_cast<float>(uv[1]));
        }
        else
        {
          triangleUVs.push_back(0.0f);
          triangleUVs.push_back(0.0f);
        }
        triangleVertexCellIds.push_back(static_cast<uint32_t>(cellId) + 1u);
        emitExtraAttrsForPoint(tri[j]);
        emitExtraAttrsForCell(cellId);
      }
      // Per-primitive exact cell id, parallel to the 3 vertices just
      // emitted, so the pick/ID pass can read it by primitive id.
      cellPrimitiveIds.push_back(static_cast<uint32_t>(cellId) + 1u);
    }
  };

  // Helper: emit one polygon or triangle-strip cell as surface triangles.
  // Polygons are fan-triangulated; strips are decomposed with the winding GL
  // uses (see P11-11A).
  auto emitSurfaceCell = [&](bool isStrip, vtkIdType npts, const vtkIdType* pts, vtkIdType cellId)
  {
    bool singlePassEdges = this->Internals->SurfaceUsesIndexedEntry;

    if (!isStrip)
    {
      // VTK_SURFACE: Fan-triangulate polygon for filled rendering
      for (vtkIdType i = 1; i < npts - 1; ++i)
      {
        vtkIdType tri[3] = { pts[0], pts[i], pts[i + 1] };
        uint32_t packed = singlePassEdges ? packedEdgeFlags(tri, npts, pts) : 0;
        emitSurfaceTriangle(tri, cellId, packed);
      }
    }
    else
    {
      // P11-11A: Triangle strips — decompose to triangles the same way GL's
      // AppendStripIndexBuffer does: tri_j = (v_j, v_{j+1+j%2}, v_{j+1+(j+1)%2}).
      for (vtkIdType j = 0; j < npts - 2; ++j)
      {
        vtkIdType tri[3] = { pts[j], pts[j + 1 + j % 2], pts[j + 1 + (j + 1) % 2] };
        uint32_t packed = 0;
        if (singlePassEdges)
        {
          // Consecutive strip triangles share edge (v_{j+1}, v_{j+2}); the
          // remaining edges of each triangle are strip boundary. In
          // packedEdgeFlags bit order (edge opposite corner 0, 1, 2):
          //   bit0 (tri[1],tri[2]) — boundary only for the last triangle
          //   bit1 (tri[2],tri[0]) — boundary for j even or the first triangle
          //   bit2 (tri[0],tri[1]) — boundary for j odd or the first triangle
          packed = (j == npts - 3 ? 1u : 0u)
                 | ((j == 0 || j % 2 == 0) ? 2u : 0u)
                 | ((j == 0 || j % 2 == 1) ? 4u : 0u);
        }
        emitSurfaceTriangle(tri, cellId, packed);
      }
    }
  };

  // P2-2A: process polygon cells (filled surface or wireframe edges).
  if (polys && polys->GetNumberOfCells() > 0)
  {
    vtkIdType npts;
    const vtkIdType* pts;
    polys->InitTraversal();
    while (polys->GetNextCell(npts, pts))
    {
      if (npts < 3)
      {
        // Degenerate cell: advance the cell id so later cells keep their true
        // index (picking/coloring) instead of shifting by one.
        polyCellIdx++;
        continue;
      }
      if (representation == VTK_WIREFRAME)
      {
        emitWireframeCell(false, npts, pts, polyCellIdx);
      }
      else
      {
        emitSurfaceCell(false, npts, pts, polyCellIdx);
      }
      polyCellIdx++;
    }
  }

  if (DebugTextureMappedGeometryEnabled() && polys && polys->GetNumberOfCells() > 0)
  {
    fprintf(stderr,
      "[DBG-TMG] polyCellOffset=%lld numVerts=%lld numLines=%lld cellFlag=%d normalArray=%s mappedColors=%s useCellTexture=%d useIndexBuffer=%d\n",
      (long long)polyCellOffset, (long long)polydata->GetNumberOfVerts(),
      (long long)polydata->GetNumberOfLines(), cellFlag,
      normalArray ? "yes" : "no", mappedColors ? "yes" : "no",
      (int)((cellFlag != 0) && (mappedColors != nullptr)),
      (int)useIndexBuffer);
    fprintf(stderr, "[DBG-TMG] positions=%zu tris=%zu cellColors=%zu cellPrimitiveIds=%zu triVertCellIds=%zu\n",
      positions.size() / 3, triangleIndices.size() / 3, cellColors.size() / 4,
      cellPrimitiveIds.size(), triangleVertexCellIds.size());
    for (size_t v = 0; v < positions.size() / 3; ++v)
    {
      fprintf(stderr, "  v[%zu] = (%.3f, %.3f, %.3f)\n", v,
        positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
    }
    for (size_t c = 0; c < cellColors.size() / 4; ++c)
    {
      fprintf(stderr, "  cellColor[%zu] = (%.3f, %.3f, %.3f, %.3f)\n", c,
        cellColors[c * 4], cellColors[c * 4 + 1], cellColors[c * 4 + 2], cellColors[c * 4 + 3]);
    }
    for (size_t p = 0; p < cellPrimitiveIds.size(); ++p)
    {
      fprintf(stderr, "  cellPrimId[%zu] = %u\n", p, cellPrimitiveIds[p]);
    }
  }

  // P11-11A: process triangle strips. Like GL, strips are a first-class
  // primitive type; their cells come after polys in the polydata cell array,
  // so the per-primitive cell ids (cell colors, picking) start at
  // polyCellOffset + numPolys.
  if (hasStrips)
  {
    vtkIdType stripCellIdx = polyCellOffset + (polys ? polys->GetNumberOfCells() : 0);
    vtkIdType npts;
    const vtkIdType* pts;
    strips->InitTraversal();
    while (strips->GetNextCell(npts, pts))
    {
      if (npts < 3)
      {
        // Degenerate cell: advance the cell id to preserve later cells' index.
        stripCellIdx++;
        continue;
      }
      if (representation == VTK_WIREFRAME)
      {
        emitWireframeCell(true, npts, pts, stripCellIdx);
      }
      else
      {
        emitSurfaceCell(true, npts, pts, stripCellIdx);
      }
      stripCellIdx++;
    }
  }

  // Finalize triangle/edge buffers when either polys or strips produced
  // geometry above.
  if ((polys && polys->GetNumberOfCells() > 0) || hasStrips)
  {
    // Reused by the legacy edge-overlay tube loop below (traversal locals).
    vtkIdType npts;
    const vtkIdType* pts;

    // Single-pass edges: non-indexed surfaces still route through the indirection
    // vertex entry (vertex_main_indexed reads flags by vertex_id), so build
    // an identity index buffer covering all emitted triangle vertices.
    if (this->Internals->SurfaceUsesIndexedEntry && triangleIndices.empty() && !positions.empty())
    {
      uint32_t n = static_cast<uint32_t>(positions.size() / 3);
      triangleIndices.reserve(n);
      for (uint32_t k = 0; k < n; ++k)
      {
        triangleIndices.push_back(k);
      }
    }

    if (representation == VTK_WIREFRAME)
    {
      // Wireframe: no triangles, only lines
      this->Internals->TriangleVertexCount = 0;
      this->Internals->TriangleIndexCount = 0;
      this->Internals->HasTriangles = false;
    }
    else
    {
      this->Internals->TriangleVertexCount = static_cast<uint32_t>(positions.size() / 3);
      // P2-2C: When indexed, TriangleIndexCount is the number of indices (3 per triangle).
      this->Internals->TriangleIndexCount = static_cast<uint32_t>(triangleIndices.size());
      this->Internals->HasTriangles = !positions.empty();
    }

    // P2-2B: Edge overlay — extract unique polygon boundary edges for VTK_SURFACE.
    // Legacy chord-depth overlay only; the new path bakes edges into fragment_main.
    struct EdgeInfo
    {
      vtkIdType A = 0;
      vtkIdType B = 0;
      uint32_t CellId = 0;
    };
    if (this->UseLegacyEdgeOverlay && representation == VTK_SURFACE && edgeVisibility)
    {
      std::unordered_map<EdgeKey, EdgeInfo, EdgeKeyHash> uniqueEdges;

      const vtkIdType numPolyCells = polys ? polys->GetNumberOfCells() : 0;
      if (polys)
      {
        vtkIdType edgeCellIdx = 0;
        const vtkIdType* pts = nullptr;
        vtkIdType npts = 0;
        polys->InitTraversal();
        while (polys->GetNextCell(npts, pts))
        {
          if (npts < 3)
          {
            ++edgeCellIdx;
            continue;
          }
          for (vtkIdType i = 0; i < npts; ++i)
          {
            vtkIdType a = pts[i];
            vtkIdType b = pts[(i + 1) % npts];
            // Polygon boundary edges honor the user edge flag of their
            // starting point (GL AppendTriangleIndexBuffer val & mask);
            // strip boundary edges below ignore flags like GL.
            if (!pointEdgeFlag(a))
            {
              continue;
            }
            EdgeKey key = MakeEdgeKey(a, b);
            if (uniqueEdges.find(key) == uniqueEdges.end())
            {
              EdgeInfo info;
              info.A = a;
              info.B = b;
              info.CellId = static_cast<uint32_t>(edgeCellIdx);
              uniqueEdges[key] = info;
            }
          }
          ++edgeCellIdx;
        }
      }
      // P11-11A: Triangle-strip boundary edges for the legacy edge overlay.
      // Boundary edges are the strip's true silhouette: (v0,v1), the far
      // edge (v_j, v_{j+2}) of each decomposed triangle, and the final
      // (v_{npts-2}, v_{npts-1}) — the internal (v_{j+1}, v_{j+2}) edges
      // shared between consecutive triangles are not boundary edges.
      if (hasStrips)
      {
        vtkIdType edgeCellIdx = 0;
        const vtkIdType* spts = nullptr;
        vtkIdType snpts = 0;
        strips->InitTraversal();
        while (strips->GetNextCell(snpts, spts))
        {
          if (snpts < 3)
          {
            ++edgeCellIdx;
            continue;
          }
          auto addStripEdge = [&](vtkIdType a, vtkIdType b)
          {
            EdgeKey key = MakeEdgeKey(a, b);
            if (uniqueEdges.find(key) == uniqueEdges.end())
            {
              EdgeInfo info;
              info.A = a;
              info.B = b;
              info.CellId = static_cast<uint32_t>(numPolyCells + edgeCellIdx);
              uniqueEdges[key] = info;
            }
          };
          addStripEdge(spts[0], spts[1]);
          for (vtkIdType j = 0; j < snpts - 2; ++j)
          {
            addStripEdge(spts[j], spts[j + 2]);
          }
          addStripEdge(spts[snpts - 2], spts[snpts - 1]);
          ++edgeCellIdx;
        }
      }

      if (!uniqueEdges.empty())
      {
        edgePositions.clear();
        edgeNormals.clear();
        edgeColors.clear();
        edgeUVs.clear();
        edgeIndices.clear();
        edgeVertexMap.clear();

        auto addEdgeVertex = [&](vtkIdType pointId, vtkIdType cellId = 0) -> uint32_t {
          auto it = edgeVertexMap.find(pointId);
          if (it != edgeVertexMap.end())
          {
            return it->second;
          }
          uint32_t idx = static_cast<uint32_t>(edgePositions.size() / 3);
          edgeVertexMap[pointId] = idx;

          double p[3];
          polydata->GetPoint(pointId, p);
          edgePositions.push_back(static_cast<float>((p[0] - vboShift[0]) * vboScale[0]));
          edgePositions.push_back(static_cast<float>((p[1] - vboShift[1]) * vboScale[1]));
          edgePositions.push_back(static_cast<float>((p[2] - vboShift[2]) * vboScale[2]));

          if (normalArray)
          {
            double n[3];
            GetTuple3(normalArray, pointId, n);
            edgeNormals.push_back(static_cast<float>(n[0]));
            edgeNormals.push_back(static_cast<float>(n[1]));
            edgeNormals.push_back(static_cast<float>(n[2]));
          }

          // Edges always render with the property's edge color (matching
          // vtkOpenGLPolyDataMapper, where emix fully replaces the diffuse with
          // the edge color on edge fragments regardless of scalar mapping).
          double* ec = actor->GetProperty()->GetEdgeColor();
          double eo = actor->GetProperty()->GetEdgeOpacity();
          edgeColors.push_back(static_cast<float>(ec[0]));
          edgeColors.push_back(static_cast<float>(ec[1]));
          edgeColors.push_back(static_cast<float>(ec[2]));
          edgeColors.push_back(static_cast<float>(eo));

          // P1-2: Per-vertex texture coordinates for edge overlay
          if (tcoordArray && tcoordArray->GetNumberOfTuples() > pointId)
          {
            double uv[3];
            GetTuple3(tcoordArray, pointId, uv);
            edgeUVs.push_back(static_cast<float>(uv[0]));
            edgeUVs.push_back(static_cast<float>(uv[1]));
          }
          else
          {
            edgeUVs.push_back(0.0f);
            edgeUVs.push_back(0.0f);
          }

          edgeVertexCellIds.push_back(static_cast<uint32_t>(cellId + polyCellOffset) + 1u);
          return idx;
        };

        for (const auto& kv : uniqueEdges)
        {
          vtkIdType a = kv.second.A;
          vtkIdType b = kv.second.B;
          uint32_t edgeCellId = kv.second.CellId;
          edgeIndices.push_back(addEdgeVertex(a, edgeCellId));
          edgeIndices.push_back(addEdgeVertex(b, edgeCellId));
        }

        // Edge tubes: emit each polygon's boundary as a closed loop so
        // consecutive segments share a vertex and cell id, letting the miter
        // join shader connect them into continuous tubes (matching GL's
        // fake-tube edge rendering, where coverage extends to shared vertices).
        vtkIdType polyLoopIdx = 0;
        polys->InitTraversal();
        while (polys->GetNextCell(npts, pts))
        {
          if (npts < 3)
          {
            ++polyLoopIdx;
            continue;
          }
          uint32_t loopCellId = static_cast<uint32_t>(polyLoopIdx + polyCellOffset) + 1u;
          // Emit the closing segment once more at the start of the loop so the
          // wrap-around vertex (pts[0], shared by the p_{n-1}->p_0 and p_0->p_1
          // segments) has a same-cellId neighbor on both sides. The miter shader
          // gates joins on instance_id > 0 / < segmentCount-1, so without this
          // duplicate the seam at pts[0] is never joined and shows a notch. The
          // duplicate quad exactly overlaps the loop's own closing segment, so
          // it is a no-op for opaque edges.
          edgeTubeIndices.push_back(addEdgeVertex(pts[npts - 1], polyLoopIdx));
          edgeTubeIndices.push_back(addEdgeVertex(pts[0], polyLoopIdx));
          edgeTubeCellIds.push_back(loopCellId);
          for (vtkIdType i = 0; i < npts; ++i)
          {
            uint32_t va = addEdgeVertex(pts[i], polyLoopIdx);
            uint32_t vb = addEdgeVertex(pts[(i + 1) % npts], polyLoopIdx);
            edgeTubeIndices.push_back(va);
            edgeTubeIndices.push_back(vb);
            edgeTubeCellIds.push_back(loopCellId);
          }
          ++polyLoopIdx;
        }

        // P11-11A: Edge tubes for triangle strips — emit each strip's boundary
        // edge segments (same set collected into uniqueEdges above) with the
        // strip's absolute cell id so miter joins work where boundary edges
        // share a vertex.
        if (hasStrips)
        {
          vtkIdType stripLoopIdx = 0;
          const vtkIdType* spts = nullptr;
          vtkIdType snpts = 0;
          strips->InitTraversal();
          while (strips->GetNextCell(snpts, spts))
          {
            if (snpts < 3)
            {
              ++stripLoopIdx;
              continue;
            }
            uint32_t loopCellId = static_cast<uint32_t>(numPolyCells + stripLoopIdx + polyCellOffset) + 1u;
            auto emitTubeSegment = [&](vtkIdType a, vtkIdType b)
            {
              edgeTubeIndices.push_back(addEdgeVertex(a, stripLoopIdx));
              edgeTubeIndices.push_back(addEdgeVertex(b, stripLoopIdx));
              edgeTubeCellIds.push_back(loopCellId);
            };
            emitTubeSegment(spts[0], spts[1]);
            for (vtkIdType j = 0; j < snpts - 2; ++j)
            {
              emitTubeSegment(spts[j], spts[j + 2]);
            }
            emitTubeSegment(spts[snpts - 2], spts[snpts - 1]);
            ++stripLoopIdx;
          }
        }
      }
    }
  }

  // Process lines
  vtkCellArray* lines = polydata->GetLines();
  vtkIdType lineCellIdx = lineCellOffset;
  if (lines && lines->GetNumberOfCells() > 0)
  {
    if (cellFlag != 0 && mappedColors)
    {
      // P1-1B: Cell coloring for lines — no deduplication, each segment endpoint
      // gets the cell's color (flat shading via duplicated per-vertex colors).
      uint32_t nextPointId = static_cast<uint32_t>(positions.size() / 3);

      vtkIdType npts;
      const vtkIdType* pts;
      lines->InitTraversal();
      while (lines->GetNextCell(npts, pts) && npts > 0)
      {
        const unsigned char* rgba = mappedColors->GetPointer(0);
        float cr = rgba[mappedColorIndex(lineCellIdx) * 4] / 255.0f;
        float cg = rgba[mappedColorIndex(lineCellIdx) * 4 + 1] / 255.0f;
        float cb = rgba[mappedColorIndex(lineCellIdx) * 4 + 2] / 255.0f;
        float ca = rgba[mappedColorIndex(lineCellIdx) * 4 + 3] / 255.0f;
        if (this->Internals->UseBatchOpacity)
        {
          ca = static_cast<float>(this->Internals->BatchOpacity);
        }

        for (vtkIdType i = 0; i < npts; ++i)
        {
          double pt[3];
          polydata->GetPoint(pts[i], pt);
          positions.push_back(static_cast<float>((pt[0] - vboShift[0]) * vboScale[0]));
          positions.push_back(static_cast<float>((pt[1] - vboShift[1]) * vboScale[1]));
          positions.push_back(static_cast<float>((pt[2] - vboShift[2]) * vboScale[2]));
          if (normalArray)
          {
            double n[3];
            GetTuple3(normalArray, pts[i], n);
            normals.push_back(static_cast<float>(n[0]));
            normals.push_back(static_cast<float>(n[1]));
            normals.push_back(static_cast<float>(n[2]));
          }
          surfaceColors.push_back(cr);
          surfaceColors.push_back(cg);
          surfaceColors.push_back(cb);
          surfaceColors.push_back(ca);
          // P5-5A: UV for line vertex (cell coloring path)
          if (tcoordArray && tcoordArray->GetNumberOfTuples() > pts[i])
          {
            double uv[3];
            GetTuple3(tcoordArray, pts[i], uv);
            triangleUVs.push_back(static_cast<float>(uv[0]));
            triangleUVs.push_back(static_cast<float>(uv[1]));
          }
          else
          {
            triangleUVs.push_back(0.0f);
            triangleUVs.push_back(0.0f);
          }
          emitExtraAttrsForPoint(pts[i]);
          emitExtraAttrsForCell(lineCellIdx);
          lineVertexCellIds.push_back(static_cast<uint32_t>(lineCellIdx) + 1u);
        }
        uint32_t base = nextPointId;
        nextPointId += npts;
        for (vtkIdType i = 0; i < npts - 1; ++i)
        {
          lineIndices.push_back(base + i);
          lineIndices.push_back(base + i + 1);
          lineSegmentCellIds.push_back(static_cast<uint32_t>(lineCellIdx) + 1u);
        }
        lineCellIdx++;
      }
    }
    else
    {
      // P1-1A: Point coloring (or no coloring) — deduplicate by point ID
      std::unordered_map<vtkIdType, uint32_t> pointMap;
      uint32_t nextPointId = static_cast<uint32_t>(positions.size() / 3);

      vtkIdType npts;
      const vtkIdType* pts;
      lines->InitTraversal();
      while (lines->GetNextCell(npts, pts) && npts > 0)
      {
        for (vtkIdType i = 0; i < npts; ++i)
        {
          if (pointMap.find(pts[i]) == pointMap.end())
          {
            pointMap[pts[i]] = nextPointId++;
            double pt[3];
            polydata->GetPoint(pts[i], pt);
            positions.push_back(static_cast<float>((pt[0] - vboShift[0]) * vboScale[0]));
            positions.push_back(static_cast<float>((pt[1] - vboShift[1]) * vboScale[1]));
            positions.push_back(static_cast<float>((pt[2] - vboShift[2]) * vboScale[2]));
            if (normalArray)
            {
              double n[3];
              GetTuple3(normalArray, pts[i], n);
              normals.push_back(static_cast<float>(n[0]));
              normals.push_back(static_cast<float>(n[1]));
              normals.push_back(static_cast<float>(n[2]));
            }
            // P1-1A: point color
            vtkIdType colorIdx = pts[i];
            emitSurfaceColor(colorIdx, (mappedColors && cellFlag == 0) ? mappedColors->GetPointer(0) : nullptr);
            // P5-5A: UV for line vertex (point coloring path)
            if (tcoordArray && tcoordArray->GetNumberOfTuples() > pts[i])
            {
              double uv[3];
              GetTuple3(tcoordArray, pts[i], uv);
              triangleUVs.push_back(static_cast<float>(uv[0]));
              triangleUVs.push_back(static_cast<float>(uv[1]));
            }
            else
            {
              triangleUVs.push_back(0.0f);
              triangleUVs.push_back(0.0f);
            }
            emitExtraAttrsForPoint(pts[i]);
            emitExtraAttrsForCell(lineCellIdx);
            lineVertexCellIds.push_back(static_cast<uint32_t>(lineCellIdx) + 1u);
          }
        }
        for (vtkIdType i = 0; i < npts - 1; ++i)
        {
          lineIndices.push_back(pointMap[pts[i]]);
          lineIndices.push_back(pointMap[pts[i + 1]]);
          lineSegmentCellIds.push_back(static_cast<uint32_t>(lineCellIdx) + 1u);
        }
        lineCellIdx++;
      }
    }
    this->Internals->LineIndexCount = lineIndices.size();
    this->Internals->HasLines = !lineIndices.empty();
    // P3-3A: number of line segments for instanced thick line drawing
    this->Internals->ThickLineSegmentCount = lineIndices.size() / 2;
    // P3-3B/3C: same segment count for round cap and miter join pipelines
    this->Internals->RoundCapLineSegmentCount = this->Internals->ThickLineSegmentCount;
    this->Internals->MiterJoinLineSegmentCount = this->Internals->ThickLineSegmentCount;
  }

  // Synchronize line state for wireframe polygon edges
  // that were added outside the explicit-lines block.
  if (!lineIndices.empty() && !this->Internals->HasLines)
  {
    this->Internals->LineIndexCount = lineIndices.size();
    this->Internals->HasLines = true;
    this->Internals->LinePrimitiveCount = lineSegmentCellIds.size();
    this->Internals->ThickLineSegmentCount = lineIndices.size() / 2;
    this->Internals->RoundCapLineSegmentCount = this->Internals->ThickLineSegmentCount;
    this->Internals->MiterJoinLineSegmentCount = this->Internals->ThickLineSegmentCount;
  }
  } // end if (!gpuTessUsed)

  float defaultRGBA[4];
  getOverrideOrDefaultRGBA(defaultRGBA);

  this->UploadVertexDataToMTLBuffers(mtlDevice, polydata, pd,
    mappedColors, cellFlag, rep, gpuTessUsed, defaultRGBA,
    positions, normals, surfaceColors, triangleUVs, triangleScalarCoords,
    useScalarLUT, lineIndices,
    triangleIndices, triangleEdgeFlags, trianglePos,
    edgePositions, edgeNormals, edgeColors, edgeUVs,
    edgeIndices, triangleVertexCellIds, lineVertexCellIds,
    lineSegmentCellIds, edgeVertexCellIds, edgeTubeIndices,
    edgeTubeCellIds, cellColors, cellPrimitiveIds, extraAttrArrays);
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::UploadVertexDataToMTLBuffers(void* mtlDevice,
  vtkPolyData* polydata,
  vtkPointData* pd,
  vtkUnsignedCharArray* mappedColors,
  int cellFlag,
  int representation,
  bool gpuTessUsed,
  const float defaultRGBA[4],
  std::vector<float>& positions, std::vector<float>& normals,
  const std::vector<float>& surfaceColors, const std::vector<float>& triangleUVs,
  const std::vector<float>& triangleScalarCoords, bool useScalarLUT,
  const std::vector<uint32_t>& lineIndices,
  const std::vector<uint32_t>& triangleIndices,
  const std::vector<uint32_t>& triangleEdgeFlags,
  const std::vector<float>& trianglePos,
  const std::vector<float>& edgePositions,
  std::vector<float>& edgeNormals, const std::vector<float>& edgeColors,
  const std::vector<float>& edgeUVs, const std::vector<uint32_t>& edgeIndices,
  const std::vector<uint32_t>& triangleVertexCellIds,
  const std::vector<uint32_t>& lineVertexCellIds,
  const std::vector<uint32_t>& lineSegmentCellIds,
  const std::vector<uint32_t>& edgeVertexCellIds,
  const std::vector<uint32_t>& edgeTubeIndices,
  const std::vector<uint32_t>& edgeTubeCellIds,
  const std::vector<float>& cellColors,
  const std::vector<uint32_t>& cellPrimitiveIds,
  std::unordered_map<std::string, std::vector<float>>& extraAttrArrays)
{
  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  // VBO coordinate shift/scale (see BuildGeometryBuffers): positions are baked
  // as (pt - VBOShift) * VBOScale; identity when disabled.
  const double* vboShift = this->Internals->VBOShift;
  const double* vboScale = this->Internals->VBOScale;

  if (!positions.empty())
  {
    id<MTLBuffer> posBuffer = [device
      newBufferWithBytes:positions.data()
                 length:positions.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->VertexPositionBuffer, posBuffer);
  }
  if (!normals.empty())
  {
    id<MTLBuffer> normBuffer = [device
      newBufferWithBytes:normals.data()
                 length:normals.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->VertexNormalBuffer, normBuffer);
  }
  // Vertex descriptor always requires a buffer at index 1 for normals.
  else if (!positions.empty())
  {
    normals.assign(positions.size(), 0.0f);
    for (size_t i = 1; i < normals.size(); i += 3)
    {
      normals[i] = 1.0f;
    }
    id<MTLBuffer> normBuf2 = [device
      newBufferWithBytes:normals.data()
                 length:normals.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->VertexNormalBuffer, normBuf2);
  }
  if (!lineIndices.empty())
  {
    id<MTLBuffer> lineIdxBuf = [device
      newBufferWithBytes:lineIndices.data()
                 length:lineIndices.size() * sizeof(uint32_t)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->LineIndexBuffer, lineIdxBuf);
  }

  // P2-2C: Create triangle index buffer for deduplicated geometry
  if (!triangleIndices.empty())
  {
    id<MTLBuffer> triIdxBuf = [device
      newBufferWithBytes:triangleIndices.data()
                 length:triangleIndices.size() * sizeof(uint32_t)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->IndexBuffer, triIdxBuf);
  }

  // Single-pass edges: per-triangle-corner boundary flags + corner positions (CPU paths)
  if (!triangleEdgeFlags.empty())
  {
    id<MTLBuffer> flagBuf = [device
      newBufferWithBytes:triangleEdgeFlags.data()
                 length:triangleEdgeFlags.size() * sizeof(uint32_t)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->TriangleEdgeFlagBuffer, flagBuf);

    if (!trianglePos.empty())
    {
      id<MTLBuffer> posBuf = [device
        newBufferWithBytes:trianglePos.data()
                   length:trianglePos.size() * sizeof(float)
                  options:MTLResourceStorageModeShared];
      vtkMetalMRC::AssignConsumed(this->Internals->TrianglePosBuffer, posBuf);
    }
  }

  // P2-2B: Create edge geometry buffers for wireframe overlay on surfaces
  if (!edgeIndices.empty() && !edgePositions.empty())
  {
    if (edgeNormals.empty())
    {
      edgeNormals.assign(edgePositions.size(), 0.0f);
      for (size_t i = 1; i < edgeNormals.size(); i += 3)
      {
        edgeNormals[i] = 1.0f;
      }
    }

    id<MTLBuffer> posBuffer =
      [device newBufferWithBytes:edgePositions.data()
                          length:edgePositions.size() * sizeof(float)
                         options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->EdgeVertexPositionBuffer, posBuffer);

    id<MTLBuffer> normBuffer =
      [device newBufferWithBytes:edgeNormals.data()
                          length:edgeNormals.size() * sizeof(float)
                         options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->EdgeVertexNormalBuffer, normBuffer);

    if (!edgeColors.empty())
    {
      id<MTLBuffer> colorBuffer =
        [device newBufferWithBytes:edgeColors.data()
                            length:edgeColors.size() * sizeof(float)
                           options:MTLResourceStorageModeShared];
      vtkMetalMRC::AssignConsumed(this->Internals->EdgeSurfaceColorBuffer, colorBuffer);
    }

    // P1-2: Upload edge overlay UV coordinates (float2 per vertex)
    if (!edgeUVs.empty())
    {
      id<MTLBuffer> uvBuffer =
        [device newBufferWithBytes:edgeUVs.data()
                            length:edgeUVs.size() * sizeof(float)
                           options:MTLResourceStorageModeShared];
      vtkMetalMRC::AssignConsumed(this->Internals->EdgeUVBuffer, uvBuffer);
    }

    id<MTLBuffer> idxBuffer =
      [device newBufferWithBytes:edgeIndices.data()
                          length:edgeIndices.size() * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->EdgeIndexBuffer, idxBuffer);

    this->Internals->EdgeIndexCount = edgeIndices.size();
    this->Internals->EdgeVertexCount = edgePositions.size() / 3;
    this->Internals->HasEdgeOverlay = true;

    if (!edgeVertexCellIds.empty())
    {
      id<MTLBuffer> cellIdBuf =
        [device newBufferWithBytes:edgeVertexCellIds.data()
                            length:edgeVertexCellIds.size() * sizeof(uint32_t)
                           options:MTLResourceStorageModeShared];
      vtkMetalMRC::AssignConsumed(this->Internals->EdgeCellIdBuffer, cellIdBuf);
    }

    // Edge tube loop segments + cell ids (mitered thick-edge overlay)
    if (!edgeTubeIndices.empty())
    {
      id<MTLBuffer> tubeIdxBuf =
        [device newBufferWithBytes:edgeTubeIndices.data()
                            length:edgeTubeIndices.size() * sizeof(uint32_t)
                           options:MTLResourceStorageModeShared];
      vtkMetalMRC::AssignConsumed(this->Internals->EdgeTubeIndexBuffer, tubeIdxBuf);

      if (!edgeTubeCellIds.empty())
      {
        id<MTLBuffer> tubeCellBuf =
          [device newBufferWithBytes:edgeTubeCellIds.data()
                              length:edgeTubeCellIds.size() * sizeof(uint32_t)
                             options:MTLResourceStorageModeShared];
        vtkMetalMRC::AssignConsumed(this->Internals->EdgeTubeCellIdBuffer, tubeCellBuf);
      }

      uint32_t tubeCount = static_cast<uint32_t>(edgeTubeIndices.size() / 2);
      id<MTLBuffer> tubeCountBuf =
        [device newBufferWithLength:sizeof(uint32_t)
                            options:MTLResourceStorageModeShared];
      memcpy([tubeCountBuf contents], &tubeCount, sizeof(tubeCount));
      vtkMetalMRC::AssignConsumed(this->Internals->EdgeTubeSegmentCountBuffer, tubeCountBuf);
      this->Internals->EdgeTubeSegmentCount = edgeTubeIndices.size() / 2;
    }
  }

  // P1-1A/1B: Create surface color buffer (float4 per triangle/line vertex)
  if (!surfaceColors.empty())
  {
    id<MTLBuffer> surfColorBuf = [device
      newBufferWithBytes:surfaceColors.data()
                 length:surfaceColors.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->SurfaceColorBuffer, surfColorBuf);
    this->Internals->HasSurfaceColors =
        (mappedColors != nullptr) || this->Internals->UseBatchColor;

    // P2-4: Detect whether any surface color has non-opaque alpha
    bool hasNonOpaqueAlpha = false;
    for (size_t ac = 3; ac < surfaceColors.size() && !hasNonOpaqueAlpha; ac += 4)
    {
      if (surfaceColors[ac] < 0.999f)
      {
        hasNonOpaqueAlpha = true;
      }
    }
    for (size_t ac = 3; ac < cellColors.size() && !hasNonOpaqueAlpha; ac += 4)
    {
      if (cellColors[ac] < 0.999f)
      {
        hasNonOpaqueAlpha = true;
      }
    }
    this->Internals->HasSurfaceAlpha =
        this->Internals->HasSurfaceColors ||
        this->Internals->UseBatchOpacity ||
        hasNonOpaqueAlpha;
  }
  // Always provide a white color buffer so the vertex shader can always read from buffer(3)
  else if (!positions.empty())
  {
    std::vector<float> whiteColors(positions.size() / 3 * 4, 1.0f);
    id<MTLBuffer> whiteColorBuf = [device
      newBufferWithBytes:whiteColors.data()
                 length:whiteColors.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->SurfaceColorBuffer, whiteColorBuf);
  }

  // P1-1C: Scalar-texture coloring (InterpolateScalarsBeforeMapping). Upload the
  // per-vertex scalar texture coordinates (float2, parallel to the triangle
  // positions; buffer(12)) and the LUT texture created by the
  // base class in ColorTextureMap (a 2-row RGBA8 image: row 0 is the color
  // ramp, row 1 the NaN color). The fragment shader interpolates scalarCoord and
  // samples lutTexture through the linear clamp sampler — GL's
  // texture(colortexture, colorTCoordVCVSOutput.st) path — so the mapping is
  // exact, unlike the CPU-subdivision approximation it replaces.
  if (useScalarLUT && this->ColorTextureMap != nullptr && !triangleScalarCoords.empty())
  {
    id<MTLBuffer> coordBuf = [device
      newBufferWithBytes:triangleScalarCoords.data()
                 length:triangleScalarCoords.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->ScalarCoordBuffer, coordBuf);
    this->Internals->HasScalarLUT = true;

    int lutDims[3];
    this->ColorTextureMap->GetDimensions(lutDims);
    const int lutWidth = lutDims[0];
    const int lutHeight = lutDims[1];
    if (lutWidth > 0 && lutHeight > 0)
    {
      MTLTextureDescriptor* lutDesc = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                     width:static_cast<NSUInteger>(lutWidth)
                                    height:static_cast<NSUInteger>(lutHeight)
                                 mipmapped:NO];
      lutDesc.usage = MTLTextureUsageShaderRead;
      id<MTLTexture> lutTex = [device newTextureWithDescriptor:lutDesc];
      if (lutTex)
      {
        unsigned char* lutRaw =
          static_cast<unsigned char*>(this->ColorTextureMap->GetScalarPointer());
        [lutTex replaceRegion:MTLRegionMake2D(0, 0, lutWidth, lutHeight)
                  mipmapLevel:0
                    withBytes:lutRaw
                  bytesPerRow:static_cast<NSUInteger>(lutWidth * 4)];
        vtkMetalMRC::AssignConsumed(this->Internals->ScalarLUTTexture, lutTex);
      }
      else
      {
        vtkErrorMacro(<< "Failed to allocate scalar LUT texture");
        this->Internals->HasScalarLUT = false;
      }
    }
    else
    {
      this->Internals->HasScalarLUT = false;
    }

    if (this->Internals->HasScalarLUT)
    {
      if (!this->Internals->ScalarLUTSampler)
      {
        // GL renders the 2-row LUT (row 0 = ramp, row 1 = NaN) effectively row-0-only.
        // Linear filtering would blend the ramp with the NaN row at t = 0.49 (the
        // non-NaN texture coordinate) and mute the colors, so use nearest filtering.
        MTLSamplerDescriptor* lutSDesc = [[MTLSamplerDescriptor alloc] init];
        lutSDesc.minFilter = MTLSamplerMinMagFilterNearest;
        lutSDesc.magFilter = MTLSamplerMinMagFilterNearest;
        lutSDesc.sAddressMode = MTLSamplerAddressModeClampToEdge;
        lutSDesc.tAddressMode = MTLSamplerAddressModeClampToEdge;
        this->Internals->ScalarLUTSampler = [device newSamplerStateWithDescriptor:lutSDesc];
        [lutSDesc release];
      }

      // A LUT alpha below opaque makes the surface translucent; flag it so the
      // translucent pipeline selection matches GL's opacity-aware LUT handling.
      if (!this->Internals->HasSurfaceAlpha)
      {
        unsigned char* lutRaw =
          static_cast<unsigned char*>(this->ColorTextureMap->GetScalarPointer());
        bool lutHasAlpha = false;
        for (int y = 0; y < lutHeight && !lutHasAlpha; ++y)
        {
          const unsigned char* row = lutRaw + y * lutWidth * 4;
          for (int x = 0; x < lutWidth; ++x)
          {
            if (row[x * 4 + 3] < 254)
            {
              lutHasAlpha = true;
              break;
            }
          }
        }
        this->Internals->HasSurfaceAlpha |= lutHasAlpha;
      }
    }
  }
  else
  {
    this->Internals->HasScalarLUT = false;
  }

  // Per-cell color port ("cell texture"): upload the per-primitive RGBA and
  // exact cell-id arrays built during the geometry emission above. cellColors
  // is only non-empty when useCellTexture was active, so CellColorCount > 0
  // doubles as the runtime signal that gates the fragment shader's cell-color
  // resolution (kSceneFlagHasCellTexture). The RGBA is laid out row-major into
  // a 2D RGBA8Unorm texture (matching GL's RGBA8 buffer texture) so the
  // fragment shader fetches it through the texture unit, not as a
  // device-buffer load; the row stride lets the shader's div/mod on the
  // primitive id compile to a shift and mask.
  if (!cellColors.empty())
  {
    const size_t cellCount = cellPrimitiveIds.size();
    const NSUInteger texHeight =
      static_cast<NSUInteger>((cellCount + kCellTextureWidth - 1) / kCellTextureWidth);
    MTLTextureDescriptor* texDesc = [MTLTextureDescriptor
      texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                   width:static_cast<NSUInteger>(kCellTextureWidth)
                                  height:texHeight
                               mipmapped:NO];
    texDesc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> cellColorTex = [device newTextureWithDescriptor:texDesc];
    if (cellColorTex)
    {
      // The texture is a full kCellTextureWidth x texHeight tile, but the
      // backing color vector is only cellCount*4 entries. Zero-initialize the
      // entire tile so replaceRegion: (which reads the full region) never
      // over-reads the vector for non-8192-multiple primitive counts.
      const size_t tileBytes = static_cast<size_t>(kCellTextureWidth) * texHeight * 4;
      std::vector<unsigned char> bytes(tileBytes, 0);
      for (size_t i = 0; i < cellColors.size(); ++i)
      {
        bytes[i] = static_cast<unsigned char>(std::min(1.0f, std::max(0.0f, cellColors[i])) * 255.0f +
          0.5f);
      }
      [cellColorTex replaceRegion:MTLRegionMake2D(0, 0, kCellTextureWidth, texHeight)
                      mipmapLevel:0
                        withBytes:bytes.data()
                      bytesPerRow:kCellTextureWidth * 4];
      vtkMetalMRC::AssignConsumed(this->Internals->CellColorTexture, cellColorTex);
    }
    else
    {
      vtkErrorMacro(<< "Failed to allocate CellColorTexture for " << cellCount << " cells");
    }

    this->Internals->CellColorCount = static_cast<vtkIdType>(cellCount);
  }

  // Per-primitive cell ids for the pick/ID pass. Uploaded whenever triangles
  // were emitted (independent of per-cell colors) so the surface fragment can
  // resolve the exact owning cell by primitive id during hardware selection,
  // even for deduplicated shared-vertex geometry.
  if (!cellPrimitiveIds.empty())
  {
    id<MTLBuffer> cellIdBuf = [device
      newBufferWithBytes:cellPrimitiveIds.data()
                 length:cellPrimitiveIds.size() * sizeof(uint32_t)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->CellPrimitiveIdBuffer, cellIdBuf);
    this->Internals->CellPrimitiveIdCount =
      static_cast<vtkIdType>(cellPrimitiveIds.size());
  }

  // P5-5A: Create triangle UV buffer (float2 per triangle/line vertex)
  if (!triangleUVs.empty())
  {
    id<MTLBuffer> uvBuf = [device
      newBufferWithBytes:triangleUVs.data()
                 length:triangleUVs.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->TriangleUVBuffer, uvBuf);
  }
  
  else if (!positions.empty())
  {
    // Always provide a zero UV buffer so the vertex shader can always read from buffer(8)
    std::vector<float> zeroUVs(positions.size() / 3 * 2, 0.0f);
    id<MTLBuffer> zeroUVBuf = [device
      newBufferWithBytes:zeroUVs.data()
                 length:zeroUVs.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->TriangleUVBuffer, zeroUVBuf);
  }

  // 8D validation: every active extra attribute must have exactly one value
  // tuple per rendered vertex, matching positions.size() / 3. Under the current
  // emission paths (point and cell lambdas gated by field association, cell
  // attrs forced onto the CPU non-indexed path) this holds by construction; a
  // mismatch here signals an emission bug, so log it loudly instead of silently
  // uploading a short buffer.
  {
    const vtkIdType vertexCount = static_cast<vtkIdType>(positions.size() / 3);
    for (const auto& attr : this->ExtraAttributes)
    {
      int comps = 1;
      vtkDataArray* da =
        (attr.second.FieldAssociation == vtkDataObject::FIELD_ASSOCIATION_CELLS)
          ? polydata->GetCellData()->GetArray(attr.second.DataArrayName.c_str())
          : polydata->GetPointData()->GetArray(attr.second.DataArrayName.c_str());
      if (da)
      {
        comps = (attr.second.ComponentNumber < 0) ? da->GetNumberOfComponents() : 1;
      }
      const size_t expected = static_cast<size_t>(vertexCount) * comps;
      const size_t actual = extraAttrArrays[attr.first].size();
      if (actual != expected)
      {
        vtkErrorMacro(<< "Extra attribute '" << attr.first
                      << "' size mismatch: expected " << expected
                      << " (" << vertexCount << " verts x " << comps << " comps)"
                      << ", got " << actual << ".");
      }
    }
  }

  // 8D: Create extra attribute buffers from per-vertex arrays built during emission.
  // Each attribute has exactly one value per rendered vertex, matching positions.size() / 3.
  for (const auto& attr : this->ExtraAttributes)
  {
    const auto& attrData = extraAttrArrays[attr.first];
    if (attrData.empty())
    {
      continue;
    }
    id<MTLBuffer> attrBuf = [device
      newBufferWithBytes:attrData.data()
                 length:attrData.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->ExtraAttributeBuffers[attr.first], attrBuf);

    int numComps = 1;
    vtkDataArray* da = nullptr;
    if (attr.second.FieldAssociation == vtkDataObject::FIELD_ASSOCIATION_POINTS)
    {
      da = polydata->GetPointData()->GetArray(attr.second.DataArrayName.c_str());
    }
    else if (attr.second.FieldAssociation == vtkDataObject::FIELD_ASSOCIATION_CELLS)
    {
      da = polydata->GetCellData()->GetArray(attr.second.DataArrayName.c_str());
    }
    if (da)
    {
      numComps = (attr.second.ComponentNumber < 0) ? da->GetNumberOfComponents() : 1;
    }
    this->Internals->ExtraAttributeComponentCounts[attr.first] = numComps;
  }

  // P6-6A: When GPU tessellation produced edge overlay, assign edge vertex buffers
  // to point to the same per-point vertex buffers as triangles (shared vertex data).
  if (gpuTessUsed && this->Internals->HasEdgeOverlay)
  {
    vtkMetalMRC::AssignRetained(
        this->Internals->EdgeVertexPositionBuffer,
        this->Internals->VertexPositionBuffer);

    vtkMetalMRC::AssignRetained(
        this->Internals->EdgeVertexNormalBuffer,
        this->Internals->VertexNormalBuffer);

    vtkMetalMRC::AssignRetained(
        this->Internals->EdgeSurfaceColorBuffer,
        this->Internals->SurfaceColorBuffer);

    if (this->Internals->TriangleUVBuffer)
    {
      vtkMetalMRC::AssignRetained(
          this->Internals->EdgeUVBuffer,
          this->Internals->TriangleUVBuffer);
    }
  }

  // P2-8: Create per-vertex cell ID buffer for triangles
  if (!triangleVertexCellIds.empty())
  {
    id<MTLBuffer> cellIdBuf =
      [device newBufferWithBytes:triangleVertexCellIds.data()
                          length:triangleVertexCellIds.size() * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->TriangleCellIdBuffer, cellIdBuf);

    this->Internals->TrianglePrimitiveCount = triangleVertexCellIds.size() / 3;
  }

  // P2-8: Create per-vertex cell ID buffer for lines
  if (!lineVertexCellIds.empty())
  {
    id<MTLBuffer> cellIdBuf =
      [device newBufferWithBytes:lineVertexCellIds.data()
                          length:lineVertexCellIds.size() * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->LineCellIdBuffer, cellIdBuf);

    this->Internals->LinePrimitiveCount = lineSegmentCellIds.size();
  }

  // P2-8: Create per-segment cell ID buffer for thick/round/miter lines
  if (!lineSegmentCellIds.empty())
  {
    id<MTLBuffer> segCellIdBuf =
      [device newBufferWithBytes:lineSegmentCellIds.data()
                          length:lineSegmentCellIds.size() * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->LineSegmentCellIdBuffer, segCellIdBuf);
  }

  // Prop ID buffer — PickIds {propId, compositeIndex}
  {
    PickIds ids = { 0, 0 };
    id<MTLBuffer> propIdBuf = [device
      newBufferWithBytes:&ids
                 length:sizeof(PickIds)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->PropIdBuffer, propIdBuf);
  }

  // Build point buffers — all unique point positions with an identity connectivity map.
  vtkIdType numPts = polydata->GetNumberOfPoints();
  // Vertex cells are drawn as points under any representation (matching GL).
  this->Internals->HasVerts =
    polydata->GetVerts() != nullptr && polydata->GetVerts()->GetNumberOfCells() > 0;
  if (numPts > 0)
  {
    std::vector<float> pointPositions(numPts * 3);
    for (vtkIdType i = 0; i < numPts; ++i)
    {
      double pt[3];
      polydata->GetPoint(i, pt);
      pointPositions[i * 3] =
        static_cast<float>((pt[0] - vboShift[0]) * vboScale[0]);
      pointPositions[i * 3 + 1] =
        static_cast<float>((pt[1] - vboShift[1]) * vboScale[1]);
      pointPositions[i * 3 + 2] =
        static_cast<float>((pt[2] - vboShift[2]) * vboScale[2]);
    }
    id<MTLBuffer> ptPosBuf = [device
      newBufferWithBytes:pointPositions.data()
                 length:pointPositions.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->PointPositionBuffer, ptPosBuf);

    // Point normals — from polydata if available, otherwise default (0,0,1).
    // Matches WebGPU: reads point_normals SSBO indexed by point_id.
    std::vector<float> pointNormals(numPts * 3);
    vtkDataArray* ptNormalArray = nullptr;
    if (pd->GetNormals())
    {
      ptNormalArray = pd->GetNormals();
    }
    if (ptNormalArray && ptNormalArray->GetNumberOfTuples() >= numPts)
    {
      for (vtkIdType i = 0; i < numPts; ++i)
      {
        double n[3];
        GetTuple3(ptNormalArray, i, n);
        pointNormals[i * 3] = static_cast<float>(n[0]);
        pointNormals[i * 3 + 1] = static_cast<float>(n[1]);
        pointNormals[i * 3 + 2] = static_cast<float>(n[2]);
      }
    }
    else
    {
      // Default normal facing camera (0,0,1) — matches WebGPU fallback
      for (vtkIdType i = 0; i < numPts; ++i)
      {
        pointNormals[i * 3] = 0.0f;
        pointNormals[i * 3 + 1] = 0.0f;
        pointNormals[i * 3 + 2] = 1.0f;
      }
    }
    id<MTLBuffer> ptNormBuf = [device
      newBufferWithBytes:pointNormals.data()
                 length:pointNormals.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->PointNormalBuffer, ptNormBuf);

    // Point colors — from MapScalars (per-point RGBA), batch override, or default white.
    // Matches WebGPU: reads point_colors SSBO indexed by point_id.
    // Note: mappedColors and cellFlag are already set from the early MapScalars call above.
    std::vector<float> pointColors(numPts * 4, 1.0f);
    this->Internals->HasPointColors = false;
    if (this->Internals->UseBatchColor || this->Internals->UseBatchOpacity)
    {
      this->Internals->HasPointColors = true;
      for (vtkIdType i = 0; i < numPts; ++i)
      {
        pointColors[i * 4] = defaultRGBA[0];
        pointColors[i * 4 + 1] = defaultRGBA[1];
        pointColors[i * 4 + 2] = defaultRGBA[2];
        pointColors[i * 4 + 3] = defaultRGBA[3];
      }
    }
    else if (mappedColors && cellFlag == 0 &&
        mappedColors->GetNumberOfTuples() >= numPts)
    {
      this->Internals->HasPointColors = true;
      const unsigned char* rgba = mappedColors->GetPointer(0);
      // Per-point colors — normalize unsigned char RGBA to float [0,1]
      for (vtkIdType i = 0; i < numPts; ++i)
      {
        pointColors[i * 4] = rgba[i * 4] / 255.0f;
        pointColors[i * 4 + 1] = rgba[i * 4 + 1] / 255.0f;
        pointColors[i * 4 + 2] = rgba[i * 4 + 2] / 255.0f;
        pointColors[i * 4 + 3] = rgba[i * 4 + 3] / 255.0f;
      }
    }
    else if (mappedColors && cellFlag == 1 && this->Internals->HasVerts)
    {
      // Cell-scalar coloring with vertex cells: each vert cell's points take
      // the cell's mapped color, matching GL's PrimitivePoints pass which
      // resolves the color by primitive id from the cell-texture.
      this->Internals->HasPointColors = true;
      const unsigned char* rgba = mappedColors->GetPointer(0);
      vtkCellArray* vertCells = polydata->GetVerts();
      if (vertCells && mappedColors->GetNumberOfTuples() > 0)
      {
        const vtkIdType* pts = nullptr;
        vtkIdType npts = 0;
        vtkIdType cellId = 0;
        for (vertCells->InitTraversal(); vertCells->GetNextCell(npts, pts); ++cellId)
        {
          if (cellId >= mappedColors->GetNumberOfTuples())
          {
            break;
          }
          const float r = rgba[cellId * 4] / 255.0f;
          const float g = rgba[cellId * 4 + 1] / 255.0f;
          const float b = rgba[cellId * 4 + 2] / 255.0f;
          const float a = rgba[cellId * 4 + 3] / 255.0f;
          for (vtkIdType i = 0; i < npts; ++i)
          {
            const vtkIdType p = pts[i];
            if (p < 0 || p >= numPts)
            {
              continue;
            }
            pointColors[p * 4] = r;
            pointColors[p * 4 + 1] = g;
            pointColors[p * 4 + 2] = b;
            pointColors[p * 4 + 3] = a;
          }
        }
      }
    }
    id<MTLBuffer> ptColorBuf = [device
      newBufferWithBytes:pointColors.data()
                 length:pointColors.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->PointColorBuffer, ptColorBuf);

    // Point tangents — from polydata if available, otherwise default (1,0,0).
    // Matches WebGPU: reads point_tangents SSBO indexed by point_id.
    std::vector<float> pointTangents(numPts * 3, 0.0f);
    vtkDataArray* tangentArray = nullptr;
    if (pd->GetTangents())
    {
      tangentArray = pd->GetTangents();
    }
    if (tangentArray && tangentArray->GetNumberOfTuples() >= numPts)
    {
      for (vtkIdType i = 0; i < numPts; ++i)
      {
        double t[3];
        GetTuple3(tangentArray, i, t);
        pointTangents[i * 3] = static_cast<float>(t[0]);
        pointTangents[i * 3 + 1] = static_cast<float>(t[1]);
        pointTangents[i * 3 + 2] = static_cast<float>(t[2]);
      }
    }
    else
    {
      // Default tangent (1,0,0)
      for (vtkIdType i = 0; i < numPts; ++i)
      {
        pointTangents[i * 3] = 1.0f;
        pointTangents[i * 3 + 1] = 0.0f;
        pointTangents[i * 3 + 2] = 0.0f;
      }
    }
    id<MTLBuffer> ptTangBuf = [device
      newBufferWithBytes:pointTangents.data()
                 length:pointTangents.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->PointTangentBuffer, ptTangBuf);

    // Point UVs — from polydata if available, otherwise default (0,0).
    // Matches WebGPU: reads point_uvs SSBO indexed by point_id.
    std::vector<float> pointUVs(numPts * 2, 0.0f);
    vtkDataArray* uvArray = nullptr;
    if (pd->GetTCoords())
    {
      uvArray = pd->GetTCoords();
    }
    if (uvArray && uvArray->GetNumberOfTuples() >= numPts)
    {
      for (vtkIdType i = 0; i < numPts; ++i)
      {
        double uv[3];
        GetTuple3(uvArray, i, uv);
        pointUVs[i * 2] = static_cast<float>(uv[0]);
        pointUVs[i * 2 + 1] = static_cast<float>(uv[1]);
      }
    }
    id<MTLBuffer> ptUVBuf = [device
      newBufferWithBytes:pointUVs.data()
                 length:pointUVs.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->PointUVBuffer, ptUVBuf);

    // Point color UVs — from polydata if available, otherwise default (0,0).
    // Matches WebGPU: reads point_color_uvs SSBO indexed by point_id.
    std::vector<float> pointColorUVs(numPts * 2, 0.0f);
    // Color UVs are typically the same as regular UVs unless a separate texture channel is used.
    if (uvArray && uvArray->GetNumberOfTuples() >= numPts)
    {
      for (vtkIdType i = 0; i < numPts; ++i)
      {
        double uv[3];
        GetTuple3(uvArray, i, uv);
        pointColorUVs[i * 2] = static_cast<float>(uv[0]);
        pointColorUVs[i * 2 + 1] = static_cast<float>(uv[1]);
      }
    }
    id<MTLBuffer> ptColUVBuf = [device
      newBufferWithBytes:pointColorUVs.data()
                 length:pointColorUVs.size() * sizeof(float)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->PointColorUVBuffer, ptColUVBuf);

    // Connectivity: identity map — draw vertex i → point i (all points).
    std::vector<uint32_t> connectivity(numPts);
    for (vtkIdType i = 0; i < numPts; ++i)
    {
      connectivity[i] = static_cast<uint32_t>(i);
    }
    id<MTLBuffer> ptConnBuf = [device
      newBufferWithBytes:connectivity.data()
                 length:connectivity.size() * sizeof(uint32_t)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->PointConnectivityBuffer, ptConnBuf);

    // Vert-only connectivity: when vertex cells are drawn as points under a
    // surface/wireframe representation, restrict the point draw to the points
    // referenced by the vertex cells — matching GL's PrimitivePoints pass
    // (vtkOpenGLIndexBufferObject::CreatePointIndexBuffer on the verts cell
    // array). For VTK_POINTS representation all points are drawn instead, so
    // the identity map above is kept. The vertex-visibility dots pass keeps
    // using the full identity map, matching GL's CreateVertexIndexBuffer.
    this->Internals->VertPointVertexCount = 0;
    if (this->Internals->HasVerts && representation != VTK_POINTS)
    {
      vtkCellArray* vertCells = polydata->GetVerts();
      if (vertCells && vertCells->GetNumberOfCells() > 0)
      {
        std::vector<uint32_t> vertConnectivity;
        const vtkIdType* pts = nullptr;
        vtkIdType npts = 0;
        for (vertCells->InitTraversal(); vertCells->GetNextCell(npts, pts);)
        {
          for (vtkIdType i = 0; i < npts; ++i)
          {
            vertConnectivity.push_back(static_cast<uint32_t>(pts[i]));
          }
        }
        id<MTLBuffer> vertConnBuf = [device
          newBufferWithBytes:vertConnectivity.data()
                     length:vertConnectivity.size() * sizeof(uint32_t)
                    options:MTLResourceStorageModeShared];
        vtkMetalMRC::AssignConsumed(this->Internals->VertPointConnectivityBuffer, vertConnBuf);
        this->Internals->VertPointVertexCount = vertConnectivity.size();
      }
    }

    this->Internals->PointVertexCount = numPts;

    // P2-8: Point cell IDs — identity mapping (point i → cell i)
    std::vector<uint32_t> pointCellIds(numPts);
    for (vtkIdType i = 0; i < numPts; ++i)
    {
      pointCellIds[i] = static_cast<uint32_t>(i) + 1u;
    }
    id<MTLBuffer> ptCellIdBuf = [device
      newBufferWithBytes:pointCellIds.data()
                 length:pointCellIds.size() * sizeof(uint32_t)
                options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->PointCellIdBuffer, ptCellIdBuf);
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::EnsurePipelineStates(void* mtlDevice, vtkActor* actor)
{
  // 8A: Use cached sample count (set by RenderPiece before this call)
  int sampleCount = this->Internals->CachedSampleCount > 0 ? this->Internals->CachedSampleCount : 1;

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  if (!this->Internals->CachedRenderWindow)
  {
    vtkErrorMacro(<< "No render window available for shader library access");
    return;
  }

  id<MTLLibrary> library = (__bridge id<MTLLibrary>)
    this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
  if (!library)
  {
    vtkErrorMacro(<< "No shared shader library available");
    return;
  }

  // Custom shader support: when the actor carries vtkShaderProperty shader
  // replacements, the specialized surface pipelines are compiled from a
  // per-actor library built from MetalShaders.metal plus the user's
  // substitutions (cached by the render window keyed on the source text). The
  // base triangle/line pipelines below stay on the shared library — custom
  // replacements only target the surface shaders, which the specialized
  // pipelines cover.
  id<MTLLibrary> surfaceLibrary = library;
  {
    std::string customSource;
    if (BuildCustomShaderSource(actor, customSource))
    {
      id<MTLLibrary> customLib = (__bridge id<MTLLibrary>)
        this->Internals->CachedRenderWindow->GetShaderLibraryForSource(customSource);
      if (customLib)
      {
        surfaceLibrary = customLib;
      }
      else
      {
        vtkWarningMacro(<< "Custom shader library failed to compile; using the shared shader library");
      }
    }
  }
  this->Internals->EffectiveShaderLibrary = surfaceLibrary;

  // Specialized surface pipelines (the "GL way"): one shader source specialized
  // per feature set at pipeline creation via function constants. The current
  // feature mask (computed per-frame in RenderPiece) plus its emit-IDs variant
  // are ensured, so a plain opaque surface compiles to a lean program — no
  // vertexColor/uv/edge/ID varying traffic or fragment work — and selector
  // toggling never rebuilds mid-frame. The base TrianglePipeline (full feature
  // set via default function constants) remains for the peel/OIT/edge/line
  // passes.
  {
    // The map key packs the feature mask in the low bits, the enabled light
    // count in the next 4 bits, and the first light's type in the next 2 bits,
    // so one pipeline exists per (mask, lightCount, lightType) triple. The
    // feature mask uses bits 0-9 (kSurfaceFeatureLightingDisabled = 1 << 9), so
    // the light key starts at bit 10. The count and type are baked via function
    // constants kLightCount/kLightType, matching GL's shader-template unrolling
    // of the per-light code.
    const uint32_t lightKeyBits =
      (static_cast<uint32_t>(this->Internals->SurfaceLightCount) << 10) |
      (static_cast<uint32_t>(this->Internals->SurfaceLightType) << 14);
    // The effective shader library pointer (full width) is the first key
    // component so custom shader actors get their own surface pipelines (the
    // shared library is the same pointer for every plain actor).
    const uintptr_t libPtr = reinterpret_cast<uintptr_t>(surfaceLibrary);
    const uint32_t masks[2] = { this->Internals->SurfaceFeatureMask,
      this->Internals->SurfaceFeatureMask | this->Internals->kSurfaceFeatureEmitIds };
    for (uint32_t mask : masks)
    {
      const auto key = std::make_pair(libPtr,
        static_cast<uint64_t>(mask | lightKeyBits));
      if (this->Internals->TriangleSurfacePipelines.count(key) != 0)
      {
        continue;
      }

      const bool emitIds = (mask & this->Internals->kSurfaceFeatureEmitIds) != 0u;
      const bool indexedEntry = (mask & this->Internals->kSurfaceFeatureEdges) != 0u;
      const char* vName = indexedEntry ? "vertex_main_indexed" : "vertex_main";
      // Depth writing disables early-Z, so only use fragment_main (which writes
      // [[depth(any)]]) when a coincident polygon offset is active; the plain
      // surfaces take fragment_main_nodepth so the rasterizer handles depth.
      const char* fName =
        (mask & this->Internals->kSurfaceFeatureDepthOffset) != 0u
          ? "fragment_main" : "fragment_main_nodepth";

      MTLFunctionConstantValues* consts = [[MTLFunctionConstantValues alloc] init];
      BOOL cv;
      cv = (mask & this->Internals->kSurfaceFeatureColors) ? YES : NO;
      [consts setConstantValue:&cv type:MTLDataTypeBool atIndex:6];
      cv = (mask & this->Internals->kSurfaceFeatureTexture) ? YES : NO;
      [consts setConstantValue:&cv type:MTLDataTypeBool atIndex:7];
      cv = (mask & this->Internals->kSurfaceFeatureAlpha) ? YES : NO;
      [consts setConstantValue:&cv type:MTLDataTypeBool atIndex:8];
      cv = (mask & this->Internals->kSurfaceFeatureBackface) ? YES : NO;
      [consts setConstantValue:&cv type:MTLDataTypeBool atIndex:9];
      cv = (mask & this->Internals->kSurfaceFeatureEdges) ? YES : NO;
      [consts setConstantValue:&cv type:MTLDataTypeBool atIndex:10];
      cv = emitIds ? YES : NO;
      [consts setConstantValue:&cv type:MTLDataTypeBool atIndex:11];
      cv = (mask & this->Internals->kSurfaceFeatureCellTexture) ? YES : NO;
      [consts setConstantValue:&cv type:MTLDataTypeBool atIndex:12];
      int lightCount = this->Internals->SurfaceLightCount;
      [consts setConstantValue:&lightCount type:MTLDataTypeInt atIndex:13];
      int lightType = this->Internals->SurfaceLightType;
      [consts setConstantValue:&lightType type:MTLDataTypeInt atIndex:14];
      cv = (mask & this->Internals->kSurfaceFeatureScalarLUT) ? YES : NO;
      [consts setConstantValue:&cv type:MTLDataTypeBool atIndex:15];
      cv = (mask & this->Internals->kSurfaceFeatureLightingDisabled) ? YES : NO;
      [consts setConstantValue:&cv type:MTLDataTypeBool atIndex:16];

      NSError* error = nil;
      id<MTLFunction> vFunc =
        [surfaceLibrary newFunctionWithName:@(vName) constantValues:consts error:&error];
      if (!vFunc)
      {
        vtkErrorMacro(<< "Specialized surface vertex function: "
          << MetalErrorDescription(error));
        [consts release];
        continue;
      }
      id<MTLFunction> fFunc =
        [surfaceLibrary newFunctionWithName:@(fName) constantValues:consts error:&error];
      [consts release];
      if (!fFunc)
      {
        vtkErrorMacro(<< "Specialized surface fragment function: "
          << MetalErrorDescription(error));
        [vFunc release];
        continue;
      }

      MTLRenderPipelineDescriptor* specDesc = [[MTLRenderPipelineDescriptor alloc] init];
      specDesc.vertexFunction = vFunc;
      specDesc.fragmentFunction = fFunc;
      if (!indexedEntry)
      {
        MTLVertexDescriptor* vd = [[MTLVertexDescriptor alloc] init];
        vd.attributes[0].format = MTLVertexFormatFloat3;
        vd.attributes[0].offset = 0;
        vd.attributes[0].bufferIndex = 0;
        vd.attributes[1].format = MTLVertexFormatFloat3;
        vd.attributes[1].offset = 0;
        vd.attributes[1].bufferIndex = 1;
        vd.layouts[0].stride = sizeof(float) * 3;
        vd.layouts[0].stepRate = 1;
        vd.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
        vd.layouts[1].stride = sizeof(float) * 3;
        vd.layouts[1].stepRate = 1;
        vd.layouts[1].stepFunction = MTLVertexStepFunctionPerVertex;
        specDesc.vertexDescriptor = vd;
        [vd release];
      }
      specDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
      // 8A: Skip IDs attachment when MSAA is active — render pass only has 1 color attachment.
      // Declare it even for the non-emit variant: the opaque/translucent/overlay passes keep
      // the RGBA32Uint IDs texture attached whenever MSAA is inactive (see
      // vtkMetalRenderer::DeviceRender), so every pipeline bound to those passes must declare
      // attachment 1 or Metal validation fails. The emitIds constant only controls whether the
      // shader writes ids, not whether the attachment is present.
      if (sampleCount <= 1)
      {
        specDesc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA32Uint;  // P2-8: picking IDs
      }
      specDesc.colorAttachments[0].blendingEnabled = YES;
      specDesc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
      specDesc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
      specDesc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
      specDesc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
      specDesc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
      specDesc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
      specDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
      specDesc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
      specDesc.rasterSampleCount = sampleCount;

      id<MTLRenderPipelineState> pipeline =
        [device newRenderPipelineStateWithDescriptor:specDesc error:&error];
      if (!pipeline)
      {
        vtkErrorMacro(<< "Specialized surface triangle pipeline: "
          << MetalErrorDescription(error));
      }
      else
      {
        auto& entry = this->Internals->TriangleSurfacePipelines[key];
        vtkMetalMRC::AssignRetained(entry.Library, surfaceLibrary);
        vtkMetalMRC::AssignConsumed(entry.Pipeline, pipeline);
      }
      [specDesc release];
      [vFunc release];
      [fFunc release];
    }
  }

  if (this->Internals->TrianglePipeline && this->Internals->LinePipeline)
  {
    return;
  }

  // All non-specialized pipelines (base triangle/line, edge, peel, OIT) need
  // the full feature set since Metal function constants have no default values;
  // build an all-true constant set for them.
  NSError* error = nil;
  MTLFunctionConstantValues* fullConsts = [[MTLFunctionConstantValues alloc] init];
  BOOL cv = YES;
  for (NSUInteger idx = 6; idx <= 12; ++idx)
  {
    [fullConsts setConstantValue:&cv type:MTLDataTypeBool atIndex:idx];
  }
  // Full-behavior pipelines keep the runtime lightCount guard: bake the maximum
  // so the loop can iterate up to the uniform count.
  int fullLightCount = 8;
  [fullConsts setConstantValue:&fullLightCount type:MTLDataTypeInt atIndex:13];
  // kLightType is only consulted when the loop bound is exactly 1; the full
  // pipelines run the loop to the uniform count, so bake -1 to keep the type
  // read from the light uniform.
  int fullLightType = -1;
  [fullConsts setConstantValue:&fullLightType type:MTLDataTypeInt atIndex:14];
  // Base triangle/line (opaque fallback) do not read the scalar stream; the
  // specialized surface pipeline handles InterpolateScalarsBeforeMapping actors.
  BOOL fullHasScalarLUT = NO;
  [fullConsts setConstantValue:&fullHasScalarLUT type:MTLDataTypeBool atIndex:15];
  // The shared base pipeline serves actors of mixed lighting state, so keep the
  // lighting decision at runtime (fragment_main reads the scene flag); the
  // specialized surface pipelines bake it instead.
  BOOL fullLightingDisabled = NO;
  [fullConsts setConstantValue:&fullLightingDisabled type:MTLDataTypeBool atIndex:16];

  id<MTLFunction> vertexFunc =
    [library newFunctionWithName:@"vertex_main" constantValues:fullConsts error:&error];
  id<MTLFunction> fragmentFunc =
    [library newFunctionWithName:@"fragment_main" constantValues:fullConsts error:&error];
  // 1px line fragment: honors kSceneFlagLinesUnlit so lines from inputs without
  // point normals render with the flat vertex color (GL NoLighting path).
  id<MTLFunction> lineFragmentFunc =
    [library newFunctionWithName:@"fragment_main_line" constantValues:fullConsts error:&error];

  // Single-pass surface edges: when the indexed entry is active the triangle
  // pipeline reads deduplicated arrays through the index buffer (no stage_in).
  const bool indexedEntry = this->Internals->SurfaceUsesIndexedEntry;
  id<MTLFunction> triVertexFunc = indexedEntry
    ? [library newFunctionWithName:@"vertex_main_indexed" constantValues:fullConsts error:&error]
    : vertexFunc;

  if (!vertexFunc || !fragmentFunc || !lineFragmentFunc || !triVertexFunc)
  {
    vtkErrorMacro(<< "Failed to find shader functions");
    [vertexFunc release];
    [fragmentFunc release];
    [lineFragmentFunc release];
    if (triVertexFunc != vertexFunc)
    {
      [triVertexFunc release];
    }
    [fullConsts release];
    return;
  }

  MTLVertexDescriptor* vertexDesc = [[MTLVertexDescriptor alloc] init];
  vertexDesc.attributes[0].format = MTLVertexFormatFloat3;
  vertexDesc.attributes[0].offset = 0;
  vertexDesc.attributes[0].bufferIndex = 0;
  vertexDesc.attributes[1].format = MTLVertexFormatFloat3;
  vertexDesc.attributes[1].offset = 0;
  vertexDesc.attributes[1].bufferIndex = 1;
  vertexDesc.layouts[0].stride = sizeof(float) * 3;
  vertexDesc.layouts[0].stepRate = 1;
  vertexDesc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
  vertexDesc.layouts[1].stride = sizeof(float) * 3;
  vertexDesc.layouts[1].stepRate = 1;
  vertexDesc.layouts[1].stepFunction = MTLVertexStepFunctionPerVertex;

  MTLRenderPipelineDescriptor* pipelineDesc = [[MTLRenderPipelineDescriptor alloc] init];
  pipelineDesc.vertexFunction = triVertexFunc;
  pipelineDesc.fragmentFunction = fragmentFunc;
  if (!indexedEntry)
  {
    pipelineDesc.vertexDescriptor = vertexDesc;
  }
  pipelineDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
  // 8A: Skip IDs attachment when MSAA is active — render pass only has 1 color attachment
  if (sampleCount <= 1)
  {
    pipelineDesc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA32Uint;  // P2-8: picking IDs
  }

  // Enable alpha blending for transparency support
  pipelineDesc.colorAttachments[0].blendingEnabled = YES;
  pipelineDesc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
  pipelineDesc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  pipelineDesc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
  pipelineDesc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
  pipelineDesc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  pipelineDesc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;

  // Enable depth testing (matching WebGPU's depthCompare = Less, depthWriteEnabled = true)
  pipelineDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;

  // Enable backface culling (matching WebGPU's default behavior)
  pipelineDesc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;

  // 8A: Set sample count for MSAA
  pipelineDesc.rasterSampleCount = sampleCount;

  if (!this->Internals->TrianglePipeline)
  {
    this->Internals->TrianglePipeline =
      [device newRenderPipelineStateWithDescriptor:pipelineDesc error:&error];
    if (!this->Internals->TrianglePipeline)
    {
      vtkErrorMacro(<< "Triangle pipeline: " << MetalErrorDescription(error));
    }
  }

  // The line pipeline always keeps vertex_main + the attribute descriptor.
  pipelineDesc.vertexFunction = vertexFunc;
  pipelineDesc.vertexDescriptor = vertexDesc;
  pipelineDesc.inputPrimitiveTopology = MTLPrimitiveTopologyClassLine;
  pipelineDesc.fragmentFunction = lineFragmentFunc;

  if (!this->Internals->LinePipeline)
  {
    this->Internals->LinePipeline =
      [device newRenderPipelineStateWithDescriptor:pipelineDesc error:&error];
    if (!this->Internals->LinePipeline)
    {
      vtkErrorMacro(<< "Line pipeline: " << MetalErrorDescription(error));
    }
  }

  [vertexFunc release];
  [fragmentFunc release];
  [lineFragmentFunc release];
  if (triVertexFunc != vertexFunc)
  {
    [triVertexFunc release];
  }
  [fullConsts release];
  [vertexDesc release];
  [pipelineDesc release];
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::EnsurePointPipelineStates(void* mtlDevice)
{
  if (this->Internals->PointPipeline && this->Internals->PointShapedPipeline)
  {
    return;
  }

  // 8A: Use cached sample count (set by RenderPiece before this call)
  int sampleCount = this->Internals->CachedSampleCount > 0 ? this->Internals->CachedSampleCount : 1;

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  if (!this->Internals->CachedRenderWindow)
  {
    vtkErrorMacro(<< "No render window available for shader library access");
    return;
  }

  id<MTLLibrary> library = (__bridge id<MTLLibrary>)
    this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
  if (!library)
  {
    vtkErrorMacro(<< "No shared shader library available for points");
    return;
  }

  // --- Basic 1px point pipeline ---
  // vertex_point_main takes position buffer at [[buffer(0)]], scene at [[buffer(1)]]
  // No vertex descriptor needed — the shader reads from raw buffers.
  if (!this->Internals->PointPipeline)
  {
    id<MTLFunction> vFunc = [library newFunctionWithName:@"vertex_point_main"];
    id<MTLFunction> fFunc = [library newFunctionWithName:@"fragment_point_main"];
    if (vFunc && fFunc)
    {
      MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
      desc.vertexFunction = vFunc;
      desc.fragmentFunction = fFunc;
      desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
      desc.colorAttachments[0].blendingEnabled = YES;
      desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
      desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
      desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
      desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
      desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
      if (sampleCount <= 1)
      {
        desc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA32Uint;  // P2-8: picking IDs
      }
      desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
      desc.rasterSampleCount = sampleCount;

      NSError* error = nil;
      this->Internals->PointPipeline =
        [device newRenderPipelineStateWithDescriptor:desc error:&error];
      if (!this->Internals->PointPipeline)
      {
        vtkErrorMacro(<< "Point pipeline: " << MetalErrorDescription(error));
      }
      [desc release];
    }
    [vFunc release];
    [fFunc release];
  }

  // --- Shaped point pipeline (instanced triangle-strip quads) ---
  // vertex_point_shaped_main takes position buffer at [[buffer(0)]],
  // connectivity at [[buffer(1)]], scene at [[buffer(2)]].
  if (!this->Internals->PointShapedPipeline)
  {
    id<MTLFunction> vFunc = [library newFunctionWithName:@"vertex_point_shaped_main"];
    id<MTLFunction> fFunc = [library newFunctionWithName:@"fragment_point_shaped_main"];
    if (vFunc && fFunc)
    {
      MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
      desc.vertexFunction = vFunc;
      desc.fragmentFunction = fFunc;
      desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
      desc.colorAttachments[0].blendingEnabled = YES;
      desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
      desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
      desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
      desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
      desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
      if (sampleCount <= 1)
      {
        desc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA32Uint;  // P2-8: picking IDs
      }
      desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
      // No backface culling for point quads
      desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
      desc.rasterSampleCount = sampleCount;

      NSError* error = nil;
      this->Internals->PointShapedPipeline =
        [device newRenderPipelineStateWithDescriptor:desc error:&error];
      if (!this->Internals->PointShapedPipeline)
      {
        vtkErrorMacro(<< "Point shaped pipeline: " << MetalErrorDescription(error));
      }
      [desc release];
    }
    [vFunc release];
    [fFunc release];
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::EnsureEdgePipelineState(void* mtlDevice)
{
  if (this->Internals->EdgePipeline)
  {
    return;
  }

  // 8A: Use cached sample count (set by RenderPiece before this call)
  int sampleCount = this->Internals->CachedSampleCount > 0 ? this->Internals->CachedSampleCount : 1;

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  if (!this->Internals->CachedRenderWindow)
  {
    vtkErrorMacro(<< "No render window available for shader library access");
    return;
  }

  id<MTLLibrary> library = (__bridge id<MTLLibrary>)
    this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
  if (!library)
  {
    vtkErrorMacro(<< "No shared shader library available for edges");
    return;
  }

  // Edge pipeline uses vertex_main + fragment_edge_main
  // vertex_main: transforms position, outputs vertex color
  // fragment_edge_main: outputs flat edge color from uniform
  NSError* edgeError = nil;
  MTLFunctionConstantValues* fullConsts = [[MTLFunctionConstantValues alloc] init];
  BOOL cv = YES;
  for (NSUInteger idx = 6; idx <= 12; ++idx)
  {
    [fullConsts setConstantValue:&cv type:MTLDataTypeBool atIndex:idx];
  }
  // Edges never use the scalar-texture stream; keep buffer(12) unbounded reads
  // out of the vertex function.
  BOOL edgeHasScalarLUT = NO;
  [fullConsts setConstantValue:&edgeHasScalarLUT type:MTLDataTypeBool atIndex:15];
  id<MTLFunction> vFunc =
    [library newFunctionWithName:@"vertex_main" constantValues:fullConsts error:&edgeError];
  [fullConsts release];
  id<MTLFunction> fFunc = [library newFunctionWithName:@"fragment_edge_main"];
  if (vFunc && fFunc)
  {
    MTLVertexDescriptor* vertexDesc = [[MTLVertexDescriptor alloc] init];
    vertexDesc.attributes[0].format = MTLVertexFormatFloat3;
    vertexDesc.attributes[0].offset = 0;
    vertexDesc.attributes[0].bufferIndex = 0;
    vertexDesc.attributes[1].format = MTLVertexFormatFloat3;
    vertexDesc.attributes[1].offset = 0;
    vertexDesc.attributes[1].bufferIndex = 1;
    vertexDesc.layouts[0].stride = sizeof(float) * 3;
    vertexDesc.layouts[0].stepRate = 1;
    vertexDesc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
    vertexDesc.layouts[1].stride = sizeof(float) * 3;
    vertexDesc.layouts[1].stepRate = 1;
    vertexDesc.layouts[1].stepFunction = MTLVertexStepFunctionPerVertex;

    MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
    desc.vertexFunction = vFunc;
    desc.fragmentFunction = fFunc;
    desc.vertexDescriptor = vertexDesc;
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    desc.colorAttachments[0].blendingEnabled = YES;
    desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
    desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
    if (sampleCount <= 1)
    {
      desc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA32Uint;  // P2-8: picking IDs
    }
    desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassLine;
    desc.rasterSampleCount = sampleCount;

    NSError* error = nil;
    this->Internals->EdgePipeline =
      [device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!this->Internals->EdgePipeline)
    {
      vtkErrorMacro(<< "Edge pipeline: " << MetalErrorDescription(error));
    }
    [desc release];
    [vertexDesc release];
  }
  [vFunc release];
  [fFunc release];
}

//------------------------------------------------------------------------------
// Build one tube-line pipeline (thick/round-cap/miter) specialized for the
// requested lighting state: kLightingDisabled (function constant 16) bakes the
// property lighting flag at pipeline creation — the GL complexity-0 analog — so
// the unlit variant compiles with the Phong loop and fake-tube normal removed.
static id<MTLRenderPipelineState> BuildTubeLinePipelineVariant(
  id<MTLDevice> device,
  id<MTLLibrary> library,
  int sampleCount,
  const char* vertexName,
  const char* fragmentName,
  bool lightingDisabled,
  NSError** outError)
{
  MTLFunctionConstantValues* consts = [[MTLFunctionConstantValues alloc] init];
  BOOL cv = lightingDisabled ? YES : NO;
  [consts setConstantValue:&cv type:MTLDataTypeBool atIndex:16];

  NSError* error = nil;
  id<MTLFunction> vFunc =
    [library newFunctionWithName:@(vertexName) constantValues:consts error:&error];
  id<MTLFunction> fFunc =
    [library newFunctionWithName:@(fragmentName) constantValues:consts error:&error];
  [consts release];
  if (!vFunc || !fFunc)
  {
    if (outError)
    {
      *outError = error ? error : nil;
    }
    [vFunc release];
    [fFunc release];
    return nil;
  }

  MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
  desc.vertexFunction = vFunc;
  desc.fragmentFunction = fFunc;
  desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
  desc.colorAttachments[0].blendingEnabled = YES;
  desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
  desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
  if (sampleCount <= 1)
  {
    desc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA32Uint;  // P2-8: picking IDs
  }
  desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
  desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
  desc.rasterSampleCount = sampleCount;

  id<MTLRenderPipelineState> pipeline =
    [device newRenderPipelineStateWithDescriptor:desc error:&error];
  if (outError)
  {
    *outError = pipeline ? nil : error;
  }
  [desc release];
  [vFunc release];
  [fFunc release];
  return pipeline;
}

//------------------------------------------------------------------------------
// Build an OIT accumulate variant of a tube line pipeline. Unlike
// BuildTubeLinePipelineVariant this writes premultiplied color to color(0)
// (RGBA16F) and revealage to color(1) (R16F) with the same blend configuration
// as the triangle OIT pipeline (see EnsureOITPipelineStates), so translucent
// lines accumulate into the OIT textures during the order-independent pass.
// OIT always runs without MSAA, so the sample count is fixed at 1.
//------------------------------------------------------------------------------
static id<MTLRenderPipelineState> BuildOITLinePipelineVariant(
  id<MTLDevice> device,
  id<MTLLibrary> library,
  const char* vertexName,
  const char* fragmentName,
  bool lightingDisabled,
  NSError** outError)
{
  MTLFunctionConstantValues* consts = [[MTLFunctionConstantValues alloc] init];
  BOOL cv = lightingDisabled ? YES : NO;
  [consts setConstantValue:&cv type:MTLDataTypeBool atIndex:16];

  NSError* error = nil;
  id<MTLFunction> vFunc =
    [library newFunctionWithName:@(vertexName) constantValues:consts error:&error];
  id<MTLFunction> fFunc =
    [library newFunctionWithName:@(fragmentName) constantValues:consts error:&error];
  [consts release];
  if (!vFunc || !fFunc)
  {
    if (outError)
    {
      *outError = error ? error : nil;
    }
    [vFunc release];
    [fFunc release];
    return nil;
  }

  MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
  desc.vertexFunction = vFunc;
  desc.fragmentFunction = fFunc;
  // color(0): RGBA16F accumulate — RGB: (ONE, ONE) add, A: (ZERO, ONE_MINUS_SRC_ALPHA) add
  desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
  desc.colorAttachments[0].blendingEnabled = YES;
  desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
  desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  // color(1): R16F revealage — (ONE, ONE) add
  desc.colorAttachments[1].pixelFormat = MTLPixelFormatR16Float;
  desc.colorAttachments[1].blendingEnabled = YES;
  desc.colorAttachments[1].rgbBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[1].alphaBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[1].sourceRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[1].destinationRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[1].sourceAlphaBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[1].destinationAlphaBlendFactor = MTLBlendFactorOne;
  desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
  desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
  desc.rasterSampleCount = 1;

  id<MTLRenderPipelineState> pipeline =
    [device newRenderPipelineStateWithDescriptor:desc error:&error];
  if (outError)
  {
    *outError = pipeline ? nil : error;
  }
  [desc release];
  [vFunc release];
  [fFunc release];
  return pipeline;
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::EnsureThickLinePipelineState(void* mtlDevice, bool lightingDisabled)
{
  id<MTLRenderPipelineState>* storage =
    lightingDisabled ? &this->Internals->ThickLinePipelineUnlit : &this->Internals->ThickLinePipeline;
  if (*storage)
  {
    return;
  }

  // 8A: Use cached sample count (set by RenderPiece before this call)
  int sampleCount = this->Internals->CachedSampleCount > 0 ? this->Internals->CachedSampleCount : 1;

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  if (!this->Internals->CachedRenderWindow)
  {
    vtkErrorMacro(<< "No render window available for shader library access");
    return;
  }

  id<MTLLibrary> library = (__bridge id<MTLLibrary>)
    this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
  if (!library)
  {
    vtkErrorMacro(<< "No shared shader library available for thick lines");
    return;
  }

  NSError* error = nil;
  *storage = BuildTubeLinePipelineVariant(device, library, sampleCount,
    "vertex_thick_line_main", "fragment_thick_line_main", lightingDisabled, &error);
  if (!*storage)
  {
    vtkErrorMacro(<< "Thick line " << (lightingDisabled ? "unlit" : "lit")
      << " pipeline: " << MetalErrorDescription(error));
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::EnsureRoundCapLinePipelineState(void* mtlDevice, bool lightingDisabled)
{
  id<MTLRenderPipelineState>* storage =
    lightingDisabled ? &this->Internals->RoundCapLinePipelineUnlit : &this->Internals->RoundCapLinePipeline;
  if (*storage)
  {
    return;
  }

  // 8A: Use cached sample count (set by RenderPiece before this call)
  int sampleCount = this->Internals->CachedSampleCount > 0 ? this->Internals->CachedSampleCount : 1;

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  if (!this->Internals->CachedRenderWindow)
  {
    vtkErrorMacro(<< "No render window available for shader library access");
    return;
  }

  id<MTLLibrary> library = (__bridge id<MTLLibrary>)
    this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
  if (!library)
  {
    vtkErrorMacro(<< "No shared shader library available for round cap lines");
    return;
  }

  NSError* error = nil;
  *storage = BuildTubeLinePipelineVariant(device, library, sampleCount,
    "vertex_round_cap_line_main", "fragment_round_cap_line_main", lightingDisabled, &error);
  if (!*storage)
  {
    vtkErrorMacro(<< "Round cap line " << (lightingDisabled ? "unlit" : "lit")
      << " pipeline: " << MetalErrorDescription(error));
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::EnsureMiterJoinLinePipelineState(void* mtlDevice, bool lightingDisabled)
{
  id<MTLRenderPipelineState>* storage =
    lightingDisabled ? &this->Internals->MiterJoinLinePipelineUnlit : &this->Internals->MiterJoinLinePipeline;
  if (*storage)
  {
    return;
  }

  // 8A: Use cached sample count (set by RenderPiece before this call)
  int sampleCount = this->Internals->CachedSampleCount > 0 ? this->Internals->CachedSampleCount : 1;

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  if (!this->Internals->CachedRenderWindow)
  {
    vtkErrorMacro(<< "No render window available for shader library access");
    return;
  }

  id<MTLLibrary> library = (__bridge id<MTLLibrary>)
    this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
  if (!library)
  {
    vtkErrorMacro(<< "No shared shader library available for miter join lines");
    return;
  }

  NSError* error = nil;
  *storage = BuildTubeLinePipelineVariant(device, library, sampleCount,
    "vertex_miter_join_line_main", "fragment_miter_join_line_main", lightingDisabled, &error);
  if (!*storage)
  {
    vtkErrorMacro(<< "Miter join line " << (lightingDisabled ? "unlit" : "lit")
      << " pipeline: " << MetalErrorDescription(error));
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::EnsureThickLineOITPipelineState(void* mtlDevice, bool lightingDisabled)
{
  id<MTLRenderPipelineState>* storage =
    lightingDisabled ? &this->Internals->ThickLineOITPipelineUnlit : &this->Internals->ThickLineOITPipeline;
  if (*storage)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  if (!this->Internals->CachedRenderWindow)
  {
    vtkErrorMacro(<< "No render window available for shader library access");
    return;
  }

  id<MTLLibrary> library = (__bridge id<MTLLibrary>)
    this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
  if (!library)
  {
    vtkErrorMacro(<< "No shared shader library available for OIT thick lines");
    return;
  }

  NSError* error = nil;
  *storage = BuildOITLinePipelineVariant(device, library,
    "vertex_thick_line_main", "fragment_thick_line_main_oit", lightingDisabled, &error);
  if (!*storage)
  {
    vtkErrorMacro(<< "OIT thick line " << (lightingDisabled ? "unlit" : "lit")
      << " pipeline: " << MetalErrorDescription(error));
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::EnsureRoundCapLineOITPipelineState(void* mtlDevice, bool lightingDisabled)
{
  id<MTLRenderPipelineState>* storage =
    lightingDisabled ? &this->Internals->RoundCapLineOITPipelineUnlit : &this->Internals->RoundCapLineOITPipeline;
  if (*storage)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  if (!this->Internals->CachedRenderWindow)
  {
    vtkErrorMacro(<< "No render window available for shader library access");
    return;
  }

  id<MTLLibrary> library = (__bridge id<MTLLibrary>)
    this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
  if (!library)
  {
    vtkErrorMacro(<< "No shared shader library available for OIT round cap lines");
    return;
  }

  NSError* error = nil;
  *storage = BuildOITLinePipelineVariant(device, library,
    "vertex_round_cap_line_main", "fragment_round_cap_line_main_oit", lightingDisabled, &error);
  if (!*storage)
  {
    vtkErrorMacro(<< "OIT round cap line " << (lightingDisabled ? "unlit" : "lit")
      << " pipeline: " << MetalErrorDescription(error));
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::EnsureMiterJoinLineOITPipelineState(void* mtlDevice, bool lightingDisabled)
{
  id<MTLRenderPipelineState>* storage =
    lightingDisabled ? &this->Internals->MiterJoinLineOITPipelineUnlit : &this->Internals->MiterJoinLineOITPipeline;
  if (*storage)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  if (!this->Internals->CachedRenderWindow)
  {
    vtkErrorMacro(<< "No render window available for shader library access");
    return;
  }

  id<MTLLibrary> library = (__bridge id<MTLLibrary>)
    this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
  if (!library)
  {
    vtkErrorMacro(<< "No shared shader library available for OIT miter join lines");
    return;
  }

  NSError* error = nil;
  *storage = BuildOITLinePipelineVariant(device, library,
    "vertex_miter_join_line_main", "fragment_miter_join_line_main_oit", lightingDisabled, &error);
  if (!*storage)
  {
    vtkErrorMacro(<< "OIT miter join line " << (lightingDisabled ? "unlit" : "lit")
      << " pipeline: " << MetalErrorDescription(error));
  }
}

//------------------------------------------------------------------------------
// 8B: Create depth peeling pipeline states for triangle rendering.
// These use the same vertex shader (vertex_main) but peeling fragment shaders
// that output to 3 color attachments (backTemp, frontDest, depthDest).
//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::EnsurePeelPipelineStates(void* mtlDevice)
{
  if (this->Internals->TriangleInitPeelPipeline && this->Internals->TrianglePeelPipeline)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  if (!this->Internals->CachedRenderWindow)
  {
    vtkErrorMacro(<< "No render window available for shader library access");
    return;
  }

  id<MTLLibrary> library = (__bridge id<MTLLibrary>)
    this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
  if (!library)
  {
    vtkErrorMacro(<< "No shared shader library available for depth peeling");
    return;
  }

  const bool indexedEntry = this->Internals->SurfaceUsesIndexedEntry;
  NSError* peelError = nil;
  MTLFunctionConstantValues* fullConsts = [[MTLFunctionConstantValues alloc] init];
  BOOL cv = YES;
  for (NSUInteger idx = 6; idx <= 12; ++idx)
  {
    [fullConsts setConstantValue:&cv type:MTLDataTypeBool atIndex:idx];
  }
  // Peel fragments resolve scalar-texture colors at runtime (scene flag); the
  // vertex stream must interpolate scalarCoord (buffer(12)) so compile the
  // scalar path in. Translucent InterpolateScalarsBeforeMapping actors therefore
  // take this pipeline, and the triangle draw binds buffer(12)/texture(9).
  BOOL peelHasScalarLUT = YES;
  [fullConsts setConstantValue:&peelHasScalarLUT type:MTLDataTypeBool atIndex:15];
  id<MTLFunction> vertexFunc = indexedEntry
    ? [library newFunctionWithName:@"vertex_main_indexed" constantValues:fullConsts error:&peelError]
    : [library newFunctionWithName:@"vertex_main" constantValues:fullConsts error:&peelError];
  [fullConsts release];
  if (!vertexFunc)
  {
    return;
  }

  MTLVertexDescriptor* vertexDesc = [[MTLVertexDescriptor alloc] init];
  vertexDesc.attributes[0].format = MTLVertexFormatFloat3;
  vertexDesc.attributes[0].offset = 0;
  vertexDesc.attributes[0].bufferIndex = 0;
  vertexDesc.attributes[1].format = MTLVertexFormatFloat3;
  vertexDesc.attributes[1].offset = 0;
  vertexDesc.attributes[1].bufferIndex = 1;
  vertexDesc.layouts[0].stride = sizeof(float) * 3;
  vertexDesc.layouts[0].stepRate = 1;
  vertexDesc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
  vertexDesc.layouts[1].stride = sizeof(float) * 3;
  vertexDesc.layouts[1].stepRate = 1;
  vertexDesc.layouts[1].stepFunction = MTLVertexStepFunctionPerVertex;

  // --- Init peel pipeline ---
  // Outputs RG32Float (depth range) with MAX blend, depth test=Less
  if (!this->Internals->TriangleInitPeelPipeline)
  {
    id<MTLFunction> fragFunc = [library newFunctionWithName:@"fragment_peel_init"];
    if (fragFunc)
    {
      MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
      desc.vertexFunction = vertexFunc;
      desc.fragmentFunction = fragFunc;
      if (!indexedEntry)
      {
        desc.vertexDescriptor = vertexDesc;
      }
      // color(0): RG32Float (depth range) with MAX blend
      desc.colorAttachments[0].pixelFormat = MTLPixelFormatRG32Float;
      desc.colorAttachments[0].blendingEnabled = YES;
      desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationMax;
      desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationMax;
      desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
      // No IDs attachment during peeling
      desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
      desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
      desc.rasterSampleCount = this->Internals->CachedSampleCount > 0
        ? this->Internals->CachedSampleCount : 1;

      NSError* error = nil;
      this->Internals->TriangleInitPeelPipeline =
        [device newRenderPipelineStateWithDescriptor:desc error:&error];
      if (!this->Internals->TriangleInitPeelPipeline)
      {
        vtkErrorMacro(<< "Init peel pipeline: " << MetalErrorDescription(error));
      }
      [desc release];
    }
    [fragFunc release];
  }

  // --- Main peel pipeline ---
  // Outputs to 3 color attachments: RGBA8 (backTemp), RGBA8 (frontDest), RG32Float (depthDest)
  // frontDest and depthDest use MAX blend
  if (!this->Internals->TrianglePeelPipeline)
  {
    // fragment_peel declares function constant kHasCellTexture (index 12), so
    // it must be specialized with the full feature set like the vertex entry.
    // Index 15 (kHasScalarLUT) must also be supplied: without it Metal drops the
    // scalar-texture branch and the peel pass falls back to the flat vertex
    // color. YES here so the runtime scene flag can enable the LUT path.
    MTLFunctionConstantValues* peelConsts = [[MTLFunctionConstantValues alloc] init];
    BOOL pcv = YES;
    for (NSUInteger idx = 6; idx <= 12; ++idx)
    {
      [peelConsts setConstantValue:&pcv type:MTLDataTypeBool atIndex:idx];
    }
    [peelConsts setConstantValue:&pcv type:MTLDataTypeBool atIndex:15];
    id<MTLFunction> fragFunc =
      [library newFunctionWithName:@"fragment_peel" constantValues:peelConsts error:&peelError];
    [peelConsts release];
    if (fragFunc)
    {
      MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
      desc.vertexFunction = vertexFunc;
      desc.fragmentFunction = fragFunc;
      if (!indexedEntry)
      {
        desc.vertexDescriptor = vertexDesc;
      }
      // color(0): RGBA8 (backTemp) — MAX blend, matching the GL reference
      // (vtkDualDepthPeelingPass uses glBlendEquation(GL_MAX) for all three
      // peel targets). Non-back fragments write backTemp = 0, and MAX blending
      // preserves previously peeled back fragments instead of overwriting them.
      desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
      desc.colorAttachments[0].blendingEnabled = YES;
      desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationMax;
      desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationMax;
      desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
      // color(1): RGBA8 (frontDest) — MAX blend
      desc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA8Unorm;
      desc.colorAttachments[1].blendingEnabled = YES;
      desc.colorAttachments[1].rgbBlendOperation = MTLBlendOperationMax;
      desc.colorAttachments[1].alphaBlendOperation = MTLBlendOperationMax;
      desc.colorAttachments[1].sourceRGBBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[1].destinationRGBBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[1].sourceAlphaBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[1].destinationAlphaBlendFactor = MTLBlendFactorOne;
      // color(2): RG32Float (depthDest) — MAX blend
      desc.colorAttachments[2].pixelFormat = MTLPixelFormatRG32Float;
      desc.colorAttachments[2].blendingEnabled = YES;
      desc.colorAttachments[2].rgbBlendOperation = MTLBlendOperationMax;
      desc.colorAttachments[2].alphaBlendOperation = MTLBlendOperationMax;
      desc.colorAttachments[2].sourceRGBBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[2].destinationRGBBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[2].sourceAlphaBlendFactor = MTLBlendFactorOne;
      desc.colorAttachments[2].destinationAlphaBlendFactor = MTLBlendFactorOne;
      // No depth attachment during peel passes
      desc.depthAttachmentPixelFormat = MTLPixelFormatInvalid;
      desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
      desc.rasterSampleCount = this->Internals->CachedSampleCount > 0
        ? this->Internals->CachedSampleCount : 1;

      NSError* error = nil;
      this->Internals->TrianglePeelPipeline =
        [device newRenderPipelineStateWithDescriptor:desc error:&error];
      if (!this->Internals->TrianglePeelPipeline)
      {
        vtkErrorMacro(<< "Peel pipeline: " << MetalErrorDescription(error));
      }
      [desc release];
    }
    [fragFunc release];
  }

  [vertexFunc release];
  [vertexDesc release];
}

//------------------------------------------------------------------------------
// 8C: Create the order-independent transparency accumulate pipeline state for
// triangle rendering. Uses the same vertex shader (vertex_main) and a fragment
// shader (fragment_main_oit) that outputs premultiplied color to color(0)
// (RGBA16F) and revealage to color(1) (R16F).
//
// The blend configuration mirrors vtkOrderIndependentTranslucentPass in GL:
//   glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ZERO, GL_ONE_MINUS_SRC_ALPHA)
// applied to the shader output (C*a, a):
//   color(0).rgb = C*a + dst.rgb                    (ONE, ONE)
//   color(0).a   = dst.a * (1 - a)                  (ZERO, ONE_MINUS_SRC_ALPHA)
//   color(1).r   = a + dst.r                        (ONE, ONE)
//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::EnsureOITPipelineStates(void* mtlDevice)
{
  if (this->Internals->TriangleOITPipeline)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  if (!this->Internals->CachedRenderWindow)
  {
    vtkErrorMacro(<< "No render window available for shader library access");
    return;
  }

  id<MTLLibrary> library = (__bridge id<MTLLibrary>)
    this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
  if (!library)
  {
    vtkErrorMacro(<< "No shared shader library available for OIT");
    return;
  }

  const bool indexedEntry = this->Internals->SurfaceUsesIndexedEntry;
  NSError* oitError = nil;
  MTLFunctionConstantValues* fullConsts = [[MTLFunctionConstantValues alloc] init];
  BOOL cv = YES;
  for (NSUInteger idx = 6; idx <= 12; ++idx)
  {
    [fullConsts setConstantValue:&cv type:MTLDataTypeBool atIndex:idx];
  }
  // fragment_main_oit resolves scalar-texture colors at runtime (scene flag), so
  // the vertex stream must interpolate scalarCoord (buffer(12)) — compile the
  // scalar path in; the triangle draw binds buffer(12)/texture(9).
  BOOL oitHasScalarLUT = YES;
  [fullConsts setConstantValue:&oitHasScalarLUT type:MTLDataTypeBool atIndex:15];
  id<MTLFunction> vertexFunc = indexedEntry
    ? [library newFunctionWithName:@"vertex_main_indexed" constantValues:fullConsts error:&oitError]
    : [library newFunctionWithName:@"vertex_main" constantValues:fullConsts error:&oitError];
  // fragment_main_oit declares function constant kHasCellTexture (index 12), so
  // it must be specialized with the full feature set like the vertex entry.
  id<MTLFunction> fragFunc =
    [library newFunctionWithName:@"fragment_main_oit" constantValues:fullConsts error:&oitError];
  [fullConsts release];
  if (!vertexFunc || !fragFunc)
  {
    vtkErrorMacro(<< "Failed to find OIT shader functions");
    [vertexFunc release];
    [fragFunc release];
    return;
  }

  MTLVertexDescriptor* vertexDesc = [[MTLVertexDescriptor alloc] init];
  vertexDesc.attributes[0].format = MTLVertexFormatFloat3;
  vertexDesc.attributes[0].offset = 0;
  vertexDesc.attributes[0].bufferIndex = 0;
  vertexDesc.attributes[1].format = MTLVertexFormatFloat3;
  vertexDesc.attributes[1].offset = 0;
  vertexDesc.attributes[1].bufferIndex = 1;
  vertexDesc.layouts[0].stride = sizeof(float) * 3;
  vertexDesc.layouts[0].stepRate = 1;
  vertexDesc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
  vertexDesc.layouts[1].stride = sizeof(float) * 3;
  vertexDesc.layouts[1].stepRate = 1;
  vertexDesc.layouts[1].stepFunction = MTLVertexStepFunctionPerVertex;

  MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
  desc.vertexFunction = vertexFunc;
  desc.fragmentFunction = fragFunc;
  if (!indexedEntry)
  {
    desc.vertexDescriptor = vertexDesc;
  }
  // color(0): RGBA16F accumulate — RGB: (ONE, ONE) add, A: (ZERO, ONE_MINUS_SRC_ALPHA) add
  desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
  desc.colorAttachments[0].blendingEnabled = YES;
  desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
  desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  // color(1): R16F revealage — (ONE, ONE) add
  desc.colorAttachments[1].pixelFormat = MTLPixelFormatR16Float;
  desc.colorAttachments[1].blendingEnabled = YES;
  desc.colorAttachments[1].rgbBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[1].alphaBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[1].sourceRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[1].destinationRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[1].sourceAlphaBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[1].destinationAlphaBlendFactor = MTLBlendFactorOne;
  // Depth test against the resolved opaque depth (read-only state set by the pass)
  desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
  desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
  // OIT runs without MSAA (matching depth peeling); the accumulate textures
  // are non-MSAA, so the sample count must stay 1.
  desc.rasterSampleCount = 1;

  NSError* error = nil;
  this->Internals->TriangleOITPipeline =
    [device newRenderPipelineStateWithDescriptor:desc error:&error];
  if (!this->Internals->TriangleOITPipeline)
  {
    vtkErrorMacro(<< "OIT accumulate pipeline: " << MetalErrorDescription(error));
  }
  [desc release];
  [vertexDesc release];
  [vertexFunc release];
  [fragFunc release];
}

//------------------------------------------------------------------------------
// 8C: Create the order-independent transparency accumulate pipeline for 1px
// lines. Uses vertex_main + fragment_main_line_oit, which outputs premultiplied
// color to color(0) (RGBA16F) and revealage to color(1) (R16F) like the
// triangle OIT pipeline, so 1px translucent lines accumulate during OIT.
//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::EnsureLineOITPipelineState(void* mtlDevice)
{
  if (this->Internals->LineOITPipeline)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  if (!this->Internals->CachedRenderWindow)
  {
    vtkErrorMacro(<< "No render window available for shader library access");
    return;
  }

  id<MTLLibrary> library = (__bridge id<MTLLibrary>)
    this->Internals->CachedRenderWindow->GetSharedShaderLibrary();
  if (!library)
  {
    vtkErrorMacro(<< "No shared shader library available for OIT 1px lines");
    return;
  }

  NSError* error = nil;
  MTLFunctionConstantValues* fullConsts = [[MTLFunctionConstantValues alloc] init];
  BOOL cv = YES;
  for (NSUInteger idx = 6; idx <= 12; ++idx)
  {
    [fullConsts setConstantValue:&cv type:MTLDataTypeBool atIndex:idx];
  }
  int fullLightCount = 8;
  [fullConsts setConstantValue:&fullLightCount type:MTLDataTypeInt atIndex:13];
  int fullLightType = -1;
  [fullConsts setConstantValue:&fullLightType type:MTLDataTypeInt atIndex:14];
  BOOL fullHasScalarLUT = NO;
  [fullConsts setConstantValue:&fullHasScalarLUT type:MTLDataTypeBool atIndex:15];
  BOOL fullLightingDisabled = NO;
  [fullConsts setConstantValue:&fullLightingDisabled type:MTLDataTypeBool atIndex:16];
  id<MTLFunction> vertexFunc =
    [library newFunctionWithName:@"vertex_main" constantValues:fullConsts error:&error];
  id<MTLFunction> fragFunc =
    [library newFunctionWithName:@"fragment_main_line_oit" constantValues:fullConsts error:&error];
  [fullConsts release];
  if (!vertexFunc || !fragFunc)
  {
    vtkErrorMacro(<< "Failed to find OIT 1px line shader functions");
    [vertexFunc release];
    [fragFunc release];
    return;
  }

  MTLVertexDescriptor* vertexDesc = [[MTLVertexDescriptor alloc] init];
  vertexDesc.attributes[0].format = MTLVertexFormatFloat3;
  vertexDesc.attributes[0].offset = 0;
  vertexDesc.attributes[0].bufferIndex = 0;
  vertexDesc.attributes[1].format = MTLVertexFormatFloat3;
  vertexDesc.attributes[1].offset = 0;
  vertexDesc.attributes[1].bufferIndex = 1;
  vertexDesc.layouts[0].stride = sizeof(float) * 3;
  vertexDesc.layouts[0].stepRate = 1;
  vertexDesc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
  vertexDesc.layouts[1].stride = sizeof(float) * 3;
  vertexDesc.layouts[1].stepRate = 1;
  vertexDesc.layouts[1].stepFunction = MTLVertexStepFunctionPerVertex;

  MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
  desc.vertexFunction = vertexFunc;
  desc.fragmentFunction = fragFunc;
  desc.vertexDescriptor = vertexDesc;
  // color(0): RGBA16F accumulate — RGB: (ONE, ONE) add, A: (ZERO, ONE_MINUS_SRC_ALPHA) add
  desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
  desc.colorAttachments[0].blendingEnabled = YES;
  desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
  desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  // color(1): R16F revealage — (ONE, ONE) add
  desc.colorAttachments[1].pixelFormat = MTLPixelFormatR16Float;
  desc.colorAttachments[1].blendingEnabled = YES;
  desc.colorAttachments[1].rgbBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[1].alphaBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[1].sourceRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[1].destinationRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[1].sourceAlphaBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[1].destinationAlphaBlendFactor = MTLBlendFactorOne;
  desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
  desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassLine;
  desc.rasterSampleCount = 1;

  this->Internals->LineOITPipeline =
    [device newRenderPipelineStateWithDescriptor:desc error:&error];
  if (!this->Internals->LineOITPipeline)
  {
    vtkErrorMacro(<< "OIT 1px line pipeline: " << MetalErrorDescription(error));
  }
  [desc release];
  [vertexDesc release];
  [vertexFunc release];
  [fragFunc release];
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::UpdateMaterialUniforms(void* mtlDevice, vtkActor* actor)
{
  if (!actor || !mtlDevice)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;
  vtkProperty* prop = actor->GetProperty();

  // Flat layout matching Metal shader's MaterialUniforms byte-for-byte.
  // ambientColor: rgb + ambient_intensity
  // diffuseColor: rgb + diffuse_intensity
  // specularColor: rgb + specular_intensity
  // color: base color (unused in lighting)
  // opacity, specularPower, showTexturesOnBackface, pad
  // then the same fields again for the backface material,
  // then borderColor (actor-texture ClampToBorder color + active flag).
  float mu[44];
  memset(mu, 0, sizeof(mu));

  // ambientColor.rgb = property ambient color, .w = ambient intensity
  // When batch color override is active, use the batch color for ambient too
  double ac[3];
  if (this->Internals->UseBatchColor)
  {
    ac[0] = this->Internals->BatchColor[0];
    ac[1] = this->Internals->BatchColor[1];
    ac[2] = this->Internals->BatchColor[2];
  }
  else
  {
    prop->GetAmbientColor(ac);
  }
  mu[0] = static_cast<float>(ac[0]);
  mu[1] = static_cast<float>(ac[1]);
  mu[2] = static_cast<float>(ac[2]);
  mu[3] = static_cast<float>(prop->GetAmbient());

  // diffuseColor.rgb = property diffuse color, .w = diffuse intensity
  double dc[3];
  if (this->Internals->UseBatchColor)
  {
    dc[0] = this->Internals->BatchColor[0];
    dc[1] = this->Internals->BatchColor[1];
    dc[2] = this->Internals->BatchColor[2];
  }
  else
  {
    prop->GetDiffuseColor(dc);
  }
  mu[4] = static_cast<float>(dc[0]);
  mu[5] = static_cast<float>(dc[1]);
  mu[6] = static_cast<float>(dc[2]);
  mu[7] = static_cast<float>(prop->GetDiffuse());

  // specularColor.rgb = property specular color, .w = specular intensity
  double sc[3];
  prop->GetSpecularColor(sc);
  mu[8] = static_cast<float>(sc[0]);
  mu[9] = static_cast<float>(sc[1]);
  mu[10] = static_cast<float>(sc[2]);
  mu[11] = static_cast<float>(prop->GetSpecular());

  // color = base actor color (unused in lighting shader)
  double rgb[3];
  if (this->Internals->UseBatchColor)
  {
    rgb[0] = this->Internals->BatchColor[0];
    rgb[1] = this->Internals->BatchColor[1];
    rgb[2] = this->Internals->BatchColor[2];
  }
  else
  {
    prop->GetColor(rgb);
  }
  mu[12] = static_cast<float>(rgb[0]);
  mu[13] = static_cast<float>(rgb[1]);
  mu[14] = static_cast<float>(rgb[2]);
  mu[15] = 1.0f;

  // Option A: when batch override is active, opacity is baked into vertex colors,
  // so material opacity is 1.0 to avoid double multiplication.
  // Otherwise, use the actor property opacity.
  mu[16] = (this->Internals->UseBatchColor || this->Internals->UseBatchOpacity)
    ? 1.0f
    : static_cast<float>(prop->GetOpacity());
  mu[17] = static_cast<float>(prop->GetSpecularPower());
  // mu[18] = showTexturesOnBackface (1.0 skips the texture on back faces),
  // mu[19] = padding. Matches the shader's MaterialUniforms layout.
  mu[18] = prop->GetShowTexturesOnBackface() ? 1.0f : 0.0f;
  mu[19] = 0.0f;

  // Backface material: mirror the front material, then override with the
  // actor's backface property when present (matches vtkOpenGLPolyDataMapper,
  // which substitutes the backface property's lighting params on backfaces).
  memcpy(&mu[20], &mu[0], 18 * sizeof(float));
  if (vtkProperty* backProp = actor->GetBackfaceProperty())
  {
    double bac[3], bdc[3], bsc[3], brgb[3];
    backProp->GetAmbientColor(bac);
    backProp->GetDiffuseColor(bdc);
    backProp->GetSpecularColor(bsc);
    backProp->GetColor(brgb);
    mu[20] = static_cast<float>(bac[0]);
    mu[21] = static_cast<float>(bac[1]);
    mu[22] = static_cast<float>(bac[2]);
    mu[23] = static_cast<float>(backProp->GetAmbient());
    mu[24] = static_cast<float>(bdc[0]);
    mu[25] = static_cast<float>(bdc[1]);
    mu[26] = static_cast<float>(bdc[2]);
    mu[27] = static_cast<float>(backProp->GetDiffuse());
    mu[28] = static_cast<float>(bsc[0]);
    mu[29] = static_cast<float>(bsc[1]);
    mu[30] = static_cast<float>(bsc[2]);
    mu[31] = static_cast<float>(backProp->GetSpecular());
    mu[32] = static_cast<float>(brgb[0]);
    mu[33] = static_cast<float>(brgb[1]);
    mu[34] = static_cast<float>(brgb[2]);
    mu[35] = 1.0f;
    mu[36] = static_cast<float>(backProp->GetOpacity());
    mu[37] = static_cast<float>(backProp->GetSpecularPower());
  }

  // Actor-texture ClampToBorder color (mu[40..43]): the shader clamps the
  // sample coordinates and substitutes this color where uv escapes [0,1],
  // because Metal's sampler border-color presets cannot express arbitrary
  // border colors. The flag (mu[43]) is 1.0 only for ClampToBorder textures.
  // Resolve the texture through the same selection the upload path uses so the
  // border color describes the texture actually bound for this actor.
  if (vtkTexture* tex = SelectActorDiffuseTexture(actor, this->Internals->BlockTexture.Get()))
  {
    float* bc = tex->GetBorderColor();
    mu[40] = bc[0];
    mu[41] = bc[1];
    mu[42] = bc[2];
    mu[43] = (tex->GetWrap() == vtkTexture::ClampToBorder) ? 1.0f : 0.0f;
  }

  if (!this->Internals->MaterialUniformBuffer)
  {
    this->Internals->MaterialUniformBuffer = [device
      newBufferWithLength:sizeof(mu)
                 options:MTLResourceStorageModeShared];
  }
  memcpy([this->Internals->MaterialUniformBuffer contents], mu, sizeof(mu));
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::UpdateLightUniforms(void* mtlDevice, vtkRenderer* ren)
{
  if (!mtlDevice || !ren)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  struct LightData
  {
    float position[4];
    float direction[4];
    float color[4];
    float attenuation[4];
  };

  struct LightUniforms
  {
    LightData lights[8];
    int lightCount;
    float padding[3];
  };

  LightUniforms lu;
  memset(&lu, 0, sizeof(lu));

  // Get the camera's model-view transform for view-space conversion
  vtkCamera* cam = ren->GetActiveCamera();
  vtkTransform* viewTF = cam ? cam->GetModelViewTransformObject() : nullptr;

  vtkLightCollection* lc = ren->GetLights();
  vtkLight* light;

  // Cheap change detection. The light uniforms depend only on the renderer's
  // active camera and its lights, all of which are shared by every actor the
  // renderer draws. Skip the per-light transform math and buffer upload when
  // none of those inputs changed since the last computation. Headlights use a
  // hardcoded view-space direction, so the camera only matters when at least
  // one enabled light is transformed into view space (directional/positional).
  vtkMTimeType lightKey = lc ? lc->GetMTime() : 0;
  bool lightCameraDependent = false;
  if (lc)
  {
    lc->InitTraversal();
    while ((light = lc->GetNextItem()))
    {
      lightKey = std::max(lightKey, light->GetMTime());
      if (light->GetSwitch() && light->GetLightType() != VTK_LIGHT_TYPE_HEADLIGHT)
      {
        lightCameraDependent = true;
      }
    }
  }
  if (cam && lightCameraDependent)
  {
    lightKey = std::max(lightKey, cam->GetMTime());
  }
  if (this->Internals->LightUniformBuffer && this->Internals->LightCacheRenderer == ren &&
    this->Internals->LightCacheCamera == cam && this->Internals->LightCacheMTime == lightKey)
  {
    return;
  }

  int count = 0;

  lc->InitTraversal();
  while ((light = lc->GetNextItem()) && count < 8)
  {
    if (!light->GetSwitch())
    {
      continue;
    }

    LightData& ld = lu.lights[count];

    int lightType = light->GetLightType();
    if (lightType == VTK_LIGHT_TYPE_HEADLIGHT)
    {
      // Headlight: shader uses hardcoded (0,0,-1) direction in view space
      ld.position[3] = 0.0f;
      ld.position[0] = ld.position[1] = ld.position[2] = 0.0f;
    }
    else if (light->GetPositional())
    {
      ld.position[3] = (light->GetConeAngle() < 90.0) ? 3.0f : 2.0f;

      if (viewTF)
      {
        // Transform light position into view space. Use the transformed
        // position (world space, includes any light TransformMatrix and the
        // camera->world matrix for camera lights) so it is consistent with the
        // direction below; raw GetPosition() is in the wrong space for those.
        double* lp = light->GetTransformedPosition();
        double tPos[3];
        viewTF->TransformPoint(lp, tPos);
        ld.position[0] = static_cast<float>(tPos[0]);
        ld.position[1] = static_cast<float>(tPos[1]);
        ld.position[2] = static_cast<float>(tPos[2]);

        // Transform direction into view space
        double* lfp = light->GetTransformedFocalPoint();
        double lightDir[3];
        vtkMath::Subtract(lfp, lp, lightDir);
        vtkMath::Normalize(lightDir);
        double tDir[3];
        viewTF->TransformNormal(lightDir, tDir);
        ld.direction[0] = static_cast<float>(tDir[0]);
        ld.direction[1] = static_cast<float>(tDir[1]);
        ld.direction[2] = static_cast<float>(tDir[2]);
      }
      else
      {
        double* pos = light->GetTransformedPosition();
        ld.position[0] = static_cast<float>(pos[0]);
        ld.position[1] = static_cast<float>(pos[1]);
        ld.position[2] = static_cast<float>(pos[2]);
        ld.direction[0] = ld.direction[1] = 0.0f;
        ld.direction[2] = -1.0f;
      }
    }
    else
    {
      // Directional or camera light — transform direction to view space
      ld.position[3] = 1.0f;
      ld.position[0] = ld.position[1] = ld.position[2] = 0.0f;

      if (viewTF)
      {
        double* lfp = light->GetTransformedFocalPoint();
        double* lp = light->GetTransformedPosition();
        double lightDir[3];
        vtkMath::Subtract(lfp, lp, lightDir);
        vtkMath::Normalize(lightDir);
        double tDir[3];
        viewTF->TransformNormal(lightDir, tDir);
        ld.direction[0] = static_cast<float>(tDir[0]);
        ld.direction[1] = static_cast<float>(tDir[1]);
        ld.direction[2] = static_cast<float>(tDir[2]);
      }
      else
      {
        ld.direction[0] = ld.direction[1] = 0.0f;
        ld.direction[2] = -1.0f;
      }
    }

    ld.direction[3] = static_cast<float>(light->GetConeAngle());

    double diffColor[3];
    light->GetDiffuseColor(diffColor);
    float intensity = static_cast<float>(light->GetIntensity());
    ld.color[0] = static_cast<float>(diffColor[0]) * intensity;
    ld.color[1] = static_cast<float>(diffColor[1]) * intensity;
    ld.color[2] = static_cast<float>(diffColor[2]) * intensity;
    ld.color[3] = 1.0f;

    double attenValues[3];
    light->GetAttenuationValues(attenValues);
    ld.attenuation[0] = static_cast<float>(attenValues[0]);
    ld.attenuation[1] = static_cast<float>(attenValues[1]);
    ld.attenuation[2] = static_cast<float>(attenValues[2]);
    ld.attenuation[3] = static_cast<float>(light->GetExponent());

    count++;
  }

  lu.lightCount = count;
  this->Internals->SurfaceLightCount = lu.lightCount;
  // Bake the first light's shader type (position.w carries it: 0 headlight,
  // 1 directional/camera, 2 point, 3 spot). With no lights the first slot is
  // zeroed (headlight type), which is irrelevant since the fragments fall back
  // to flat NoLighting shading when lights.lightCount == 0, matching GL's
  // complexity-0 shader for light-less renderers.
  this->Internals->SurfaceLightType = (int)lu.lights[0].position[3];

  if (!this->Internals->LightUniformBuffer)
  {
    this->Internals->LightUniformBuffer = [device
      newBufferWithLength:sizeof(LightUniforms)
                 options:MTLResourceStorageModeShared];
  }
  memcpy([this->Internals->LightUniformBuffer contents], &lu, sizeof(LightUniforms));
  this->Internals->LightCacheRenderer = ren;
  this->Internals->LightCacheCamera = cam;
  this->Internals->LightCacheMTime = lightKey;
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::UpdateCoincidentOffsetUniforms(void* mtlDevice, vtkActor* actor)
{
  if (!mtlDevice || !actor)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  // CoincidentOffsetUniforms layout: 5 floats (20 bytes)
  // Matches Metal shader's CoincidentOffsetUniforms struct.
  float co[5];
  memset(co, 0, sizeof(co));

  const int resolveMode = vtkMapper::GetResolveCoincidentTopology();
  if (auto* vtkmap = vtkMapper::SafeDownCast(actor->GetMapper()))
  {
    if (resolveMode == VTK_RESOLVE_POLYGON_OFFSET)
    {
      double pgFactor = 0.0, pgUnits = 0.0;
      double lnFactor = 0.0, lnUnits = 0.0;
      double ptUnits = 0.0;
      vtkmap->GetCoincidentTopologyPolygonOffsetParameters(pgFactor, pgUnits);
      vtkmap->GetCoincidentTopologyLineOffsetParameters(lnFactor, lnUnits);
      vtkmap->GetCoincidentTopologyPointOffsetParameter(ptUnits);
      co[0] = static_cast<float>(pgFactor);
      co[1] = static_cast<float>(pgUnits);
      co[2] = static_cast<float>(lnFactor);
      co[3] = static_cast<float>(lnUnits);
      co[4] = static_cast<float>(ptUnits);
    }
    else if (resolveMode == VTK_RESOLVE_SHIFT_ZBUFFER)
    {
      const double zShift = vtkMapper::GetResolveCoincidentTopologyZShift();
      co[1] = static_cast<float>(zShift * 4.0);
    }
  }

  // Triangle surface draws must write depth from the fragment stage (switching
  // to the fragment_main pipeline variant) only when a polygon offset applies,
  // mirroring GL's ReplaceShaderCoincidentOffset. Lines/points/edges keep their
  // own fragment functions which always write depth.
  this->Internals->SurfaceNeedsDepthWrite = (co[0] != 0.0f || co[1] != 0.0f);

  if (!this->Internals->CoincidentOffsetBuffer)
  {
    this->Internals->CoincidentOffsetBuffer = [device
      newBufferWithLength:sizeof(co)
                 options:MTLResourceStorageModeShared];
  }
  memcpy([this->Internals->CoincidentOffsetBuffer contents], co, sizeof(co));
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::UpdateVertexColorUniforms(void* mtlDevice, vtkActor* actor)
{
  if (!mtlDevice || !actor)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  // VertexColorUniforms layout: float4 (16 bytes)
  // Default white; overridden when vertex visibility is on.
  float vc[4] = { 1.0f, 1.0f, 1.0f, 1.0f };

  if (actor->GetProperty()->GetVertexVisibility())
  {
    // The vertex color always comes from the actor property, never from a
    // per-block color override. OpenGL mirrors this: the batched mapper skips
    // SetShaderValues for the vertices pass, so the block color never reaches
    // vertex rendering and SetPropertyShaderParameters always uploads
    // ppty->GetVertexColor() (vtkOpenGLPolyDataMapper.cxx:3218/3230).
    double vcol[3];
    actor->GetProperty()->GetVertexColor(vcol);
    vc[0] = static_cast<float>(vcol[0]);
    vc[1] = static_cast<float>(vcol[1]);
    vc[2] = static_cast<float>(vcol[2]);

    if (this->Internals->UseBatchOpacity)
    {
      vc[3] = static_cast<float>(this->Internals->BatchOpacity);
    }
    else if (this->Internals->UseBatchColor)
    {
      // Color override without explicit opacity: bake actor opacity
      vc[3] = static_cast<float>(actor->GetProperty()->GetOpacity());
    }
    else
    {
      vc[3] = 1.0f;
    }
  }

  if (!this->Internals->VertexColorBuffer)
  {
    this->Internals->VertexColorBuffer = [device
      newBufferWithLength:sizeof(vc)
                 options:MTLResourceStorageModeShared];
  }
  memcpy([this->Internals->VertexColorBuffer contents], vc, sizeof(vc));
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::UpdateEdgeColorUniform(void* mtlDevice, vtkActor* actor)
{
  if (!mtlDevice || !actor)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  float ec[4] = { 0.0f, 0.0f, 0.0f, 1.0f };

  // The edge color always comes from the actor property, never from a per-block
  // color override. OpenGL mirrors this: the edgeColor uniform is always set
  // from actor->GetProperty()->GetEdgeColor() (vtkOpenGLPolyDataMapper.cxx:2903)
  // and is never touched by the batched mapper's per-block SetShaderValues.
  vtkProperty* prop = actor->GetProperty();
  if (prop)
  {
    double ecDouble[3];
    prop->GetEdgeColor(ecDouble);
    ec[0] = static_cast<float>(ecDouble[0]);
    ec[1] = static_cast<float>(ecDouble[1]);
    ec[2] = static_cast<float>(ecDouble[2]);
  }

  if (this->Internals->UseBatchOpacity)
  {
    ec[3] = static_cast<float>(this->Internals->BatchOpacity);
  }
  else if (this->Internals->UseBatchColor)
  {
    // Color override without explicit opacity: bake actor opacity
    ec[3] = static_cast<float>(actor->GetProperty()->GetOpacity());
  }

  if (!this->Internals->EdgeColorUniformBuffer)
  {
    id<MTLBuffer> buffer =
      [device newBufferWithLength:sizeof(ec)
                          options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->EdgeColorUniformBuffer, buffer);
  }

  memcpy([this->Internals->EdgeColorUniformBuffer contents], ec, sizeof(ec));
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::UpdateEdgeUniforms(void* mtlDevice, vtkActor* actor)
{
  if (!mtlDevice || !actor)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  // Must stay layout-compatible with EdgeUniforms in MetalShaders.metal.
  struct MetalEdgeUniforms
  {
    float edgeColor[4];
    float edgeWidth;
    uint32_t flags;
    float pad;
  };

  MetalEdgeUniforms e;
  memset(&e, 0, sizeof(e));
  e.edgeColor[3] = 1.0f;
  e.edgeWidth = 1.1f;

  vtkProperty* prop = actor->GetProperty();
  if (prop)
  {
    double ecDouble[3] = { 0.0, 0.0, 0.0 };
    prop->GetEdgeColor(ecDouble);
    e.edgeColor[0] = static_cast<float>(ecDouble[0]);
    e.edgeColor[1] = static_cast<float>(ecDouble[1]);
    e.edgeColor[2] = static_cast<float>(ecDouble[2]);
    e.edgeColor[3] = static_cast<float>(prop->GetEdgeOpacity());
    double w = prop->GetUseLineWidthForEdgeThickness() ? prop->GetLineWidth() : prop->GetEdgeWidth();
    if (w < 1.1)
    {
      w = 1.1;
    }
    e.edgeWidth = static_cast<float>(w);
    e.flags = (prop->GetEdgeVisibility() ? 1u : 0u) | (prop->GetRenderLinesAsTubes() ? 2u : 0u);
  }

  // The edge color always comes from the actor property, never from a per-block
  // color override (see UpdateEdgeColorUniform for the OpenGL reference).

  if (!this->Internals->EdgeUniformBuffer)
  {
    id<MTLBuffer> buffer =
      [device newBufferWithLength:sizeof(e)
                          options:MTLResourceStorageModeShared];
    vtkMetalMRC::AssignConsumed(this->Internals->EdgeUniformBuffer, buffer);
  }

  memcpy([this->Internals->EdgeUniformBuffer contents], &e, sizeof(e));

  if (DebugEdgeEnabled())
  {
    fprintf(stderr, "[DBG] UpdateEdgeUniforms act=%p edgeColor=(%f,%f,%f,%f) flags=%u\n",
      (void*)actor, e.edgeColor[0], e.edgeColor[1], e.edgeColor[2], e.edgeColor[3], e.flags);
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::UpdateClipPlaneUniforms(void* mtlDevice, vtkActor* actor)
{
  if (!mtlDevice || !actor)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  // ClipPlaneUniforms layout: float4 planes[6] (96 bytes) + int numClipPlanes (4 bytes)
  // = 100 bytes total, padded to 16-byte alignment = 112 bytes
  // Using flat float array to avoid alignment issues.
  float cp[28]; // 7 floats × 4 components = 28 floats = 112 bytes
  memset(cp, 0, sizeof(cp));

  int numPlanes = this->GetNumberOfClippingPlanes();

  if (numPlanes > 6)
  {
    vtkWarningMacro(<< "Too many clipping planes: " << numPlanes
                    << ", maximum supported is 6.");
    numPlanes = 6;
  }

  if (numPlanes > 0)
  {
    // Get the model-to-world matrix from the actor
    vtkNew<vtkMatrix4x4> modelToWorldMatrix;
    actor->GetModelToWorldMatrix(modelToWorldMatrix);

    for (int i = 0; i < numPlanes; ++i)
    {
      double planeEquation[4];
      this->GetClippingPlaneInDataCoords(modelToWorldMatrix, i, planeEquation);

      // The geometry buffers bake positions as
      //   p_vbo = (p_data - VBOShift) * VBOScale
      // and the shaders clip against those raw VBO coordinates
      // (out.modelPos = in.position). Express the data-space plane
      //   n·p_data + d = 0
      // in VBO space by substituting p_data = p_vbo / VBOScale + VBOShift:
      //   (n/VBOScale)·p_vbo + (d + n·VBOShift) = 0.
      // This is an exact substitution (VBOScale > 0), so the sign test the
      // shader performs is unchanged; without it clipping is wrong whenever
      // AUTO shift/scale is active (large/offset coordinates).
      double vboD = planeEquation[3];
      for (int k = 0; k < 3; ++k)
      {
        vboD += planeEquation[k] * this->Internals->VBOShift[k];
        planeEquation[k] /= this->Internals->VBOScale[k];
      }
      planeEquation[3] = vboD;

      // Pack plane equation (ax+by+cz+d) into the flat float array.
      // Each plane occupies 4 floats; planes are stored at cp[0..23].
      int base = i * 4;
      cp[base + 0] = static_cast<float>(planeEquation[0]);
      cp[base + 1] = static_cast<float>(planeEquation[1]);
      cp[base + 2] = static_cast<float>(planeEquation[2]);
      cp[base + 3] = static_cast<float>(planeEquation[3]);
    }
  }

  // Set numClipPlanes at offset 24 (index 24 in float array). Use memcpy to
  // avoid a strict-aliasing violation from writing an int through a float*.
  const int numPlanesInt = numPlanes;
  memcpy(&cp[24], &numPlanesInt, sizeof(numPlanesInt));

  if (!this->Internals->ClipPlaneBuffer)
  {
    this->Internals->ClipPlaneBuffer = [device
      newBufferWithLength:sizeof(cp)
                 options:MTLResourceStorageModeShared];
  }
  memcpy([this->Internals->ClipPlaneBuffer contents], cp, sizeof(cp));
}

//------------------------------------------------------------------------------
// P5-5A: Create Metal texture from actor's vtkTexture (or per-block texture)
void vtkMetalPolyDataMapper::UpdateActorTexture(void* mtlDevice, vtkActor* actor)
{
  if (!mtlDevice || !actor)
  {
    return;
  }

  id<MTLDevice> device = (id<MTLDevice>)mtlDevice;

  // P11-11B: Fall back to the property's named textures (e.g. the "mytexture"
  // beach texture used by the TestTStrips* suite) when the actor has no
  // primary texture. The Metal backend has a single diffuse sampler slot, so
  // the first named property texture stands in for it — mirroring the GL
  // mapper, which routes every bound 2D texture through the same diffuse
  // tcolor path. PBR-only slots (albedoTex, normalTex, ...) are skipped since
  // they are consumed by the PBR BRDF, not the diffuse sampler.
  vtkTexture* texture = SelectActorDiffuseTexture(actor, this->Internals->BlockTexture.Get());
  if (!texture || !texture->GetInput())
  {
    if (this->Internals->ActorTexture != nil ||
        this->Internals->ActorSampler != nil)
    {
      vtkMetalMRC::ReleaseAndNil(this->Internals->ActorTexture);
      vtkMetalMRC::ReleaseAndNil(this->Internals->ActorSampler);
      this->Internals->ActorTextureWidth = 0;
      this->Internals->ActorTextureHeight = 0;
      this->Internals->CachedTextureWrap = -1;
      this->Internals->CachedTextureMTime = 0;
      this->Internals->InvalidateRenderBundle();
    }
    return;
  }

  vtkMTimeType texMTime = texture->GetMTime();

  // Compare the MTime regardless of whether a texture was produced: an
  // unsupported texture type is cached as "processed" (CachedTextureMTime set)
  // so the error is logged once instead of every frame.
  if (texMTime == this->Internals->CachedTextureMTime)
  {
    return;
  }

  vtkImageData* image = texture->GetInput();
  vtkDataArray* scalars = image->GetPointData()->GetScalars();
  if (!scalars)
  {
    vtkMetalMRC::ReleaseAndNil(this->Internals->ActorTexture);
    vtkMetalMRC::ReleaseAndNil(this->Internals->ActorSampler);
    this->Internals->ActorTextureWidth = 0;
    this->Internals->ActorTextureHeight = 0;
    this->Internals->CachedTextureWrap = -1;
    this->Internals->CachedTextureMTime = 0;
    this->Internals->InvalidateRenderBundle();
    return;
  }

  // Guard: only unsigned char textures are supported
  if (scalars->GetDataType() != VTK_UNSIGNED_CHAR)
  {
    vtkErrorMacro(<< "vtkMetalPolyDataMapper: only unsigned char textures are currently supported");
    vtkMetalMRC::ReleaseAndNil(this->Internals->ActorTexture);
    vtkMetalMRC::ReleaseAndNil(this->Internals->ActorSampler);
    this->Internals->ActorTextureWidth = 0;
    this->Internals->ActorTextureHeight = 0;
    this->Internals->CachedTextureWrap = -1;
    this->Internals->CachedTextureMTime = texMTime;
    this->Internals->InvalidateRenderBundle();
    return;
  }

  int extent[6];
  image->GetExtent(extent);
  int width = extent[1] - extent[0] + 1;
  int height = extent[3] - extent[2] + 1;
  int numComponents = image->GetNumberOfScalarComponents();

  // Match vtkOpenGLTexture::Load: when the scalar tuple count equals the cell
  // count (a one-tuple-per-cell image like a 1x1 block texture), shrink the
  // texture dimensions by 1 along each axis. Reading the extent-sized grid
  // would otherwise access scalar data out of bounds.
  if (image->GetNumberOfCells() == scalars->GetNumberOfTuples())
  {
    if (width > 1)
    {
      --width;
    }
    if (height > 1)
    {
      --height;
    }
  }

  if (width <= 0 || height <= 0)
  {
    vtkMetalMRC::ReleaseAndNil(this->Internals->ActorTexture);
    vtkMetalMRC::ReleaseAndNil(this->Internals->ActorSampler);
    this->Internals->ActorTextureWidth = 0;
    this->Internals->ActorTextureHeight = 0;
    this->Internals->CachedTextureWrap = -1;
    this->Internals->CachedTextureMTime = 0;
    this->Internals->InvalidateRenderBundle();
    return;
  }

  // Determine pixel format — convert to RGBA8Unorm for simplicity
  MTLPixelFormat pixelFormat = MTLPixelFormatRGBA8Unorm;

  const int wrap = texture->GetWrap();
  const int xMin = extent[0];
  const int yMin = extent[2];
  const int zMin = extent[4];
  const size_t sourceRowBytes = static_cast<size_t>(width) * numComponents;
  const size_t sourceSize = sourceRowBytes * static_cast<size_t>(height);
  std::unique_ptr<unsigned char[]>& sourceSnapshot =
    this->Internals->TextureSourceSnapshot;
  bool unchanged = this->Internals->ActorTexture != nil &&
    this->Internals->ActorTextureWidth == width &&
    this->Internals->ActorTextureHeight == height &&
    this->Internals->ActorSampler != nil &&
    this->Internals->CachedTextureWrap == wrap &&
    this->Internals->TextureSourceWidth == width &&
    this->Internals->TextureSourceHeight == height &&
    this->Internals->TextureSourceComponents == numComponents &&
    sourceSnapshot != nullptr &&
    this->Internals->TextureSourceSnapshotSize == sourceSize;
  if (unchanged)
  {
    uint64_t comparedBytes = 0;
    for (int y = 0; y < height; ++y)
    {
      const unsigned char* src =
        static_cast<const unsigned char*>(image->GetScalarPointer(xMin, yMin + y, zMin));
      comparedBytes += sourceRowBytes;
      if (memcmp(sourceSnapshot.get() + static_cast<size_t>(y) * sourceRowBytes,
            src, sourceRowBytes) != 0)
      {
        unchanged = false;
        break;
      }
    }
    vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_TEXTURE_COMPARE_CALLS, 1);
    vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_TEXTURE_COMPARE_BYTES, comparedBytes);
  }
  if (unchanged)
  {
    return;
  }

  this->Internals->InvalidateRenderBundle();
  this->Internals->CachedTextureMTime = texMTime;
  if (sourceSnapshot == nullptr ||
      this->Internals->TextureSourceSnapshotSize != sourceSize)
  {
    sourceSnapshot.reset(new unsigned char[sourceSize]);
    this->Internals->TextureSourceSnapshotSize = sourceSize;
  }
  for (int y = 0; y < height; ++y)
  {
    const unsigned char* src =
      static_cast<const unsigned char*>(image->GetScalarPointer(xMin, yMin + y, zMin));
    memcpy(sourceSnapshot.get() + static_cast<size_t>(y) * sourceRowBytes,
      src, sourceRowBytes);
  }
  this->Internals->TextureSourceWidth = width;
  this->Internals->TextureSourceHeight = height;
  this->Internals->TextureSourceComponents = numComponents;

  if (!this->Internals->ActorTexture ||
      this->Internals->ActorTextureWidth != width ||
      this->Internals->ActorTextureHeight != height)
  {
    MTLTextureDescriptor* texDesc = [[MTLTextureDescriptor alloc] init];
    texDesc.textureType = MTLTextureType2D;
    texDesc.pixelFormat = pixelFormat;
    texDesc.width = width;
    texDesc.height = height;
    texDesc.mipmapLevelCount = 1;
    texDesc.usage = MTLTextureUsageShaderRead;
    texDesc.storageMode = MTLStorageModeShared;

    id<MTLTexture> newTexture = [device newTextureWithDescriptor:texDesc];
    vtkMetalMRC::AssignConsumed(this->Internals->ActorTexture, newTexture);
    [texDesc release];
    if (!this->Internals->ActorTexture)
    {
      vtkErrorMacro(<< "Failed to create Metal texture");
      return;
    }
    this->Internals->ActorTextureWidth = width;
    this->Internals->ActorTextureHeight = height;
  }

  const size_t rowBytes = static_cast<size_t>(width) * 4;
  const size_t pixelCount = static_cast<size_t>(width) * static_cast<size_t>(height);
  const unsigned char* uploadData = sourceSnapshot.get();
  if (numComponents != 4)
  {
    const size_t uploadSize = rowBytes * static_cast<size_t>(height);
    std::unique_ptr<unsigned char[]>& rgbaData =
      this->Internals->TextureUploadData;
    if (rgbaData == nullptr ||
        this->Internals->TextureUploadDataSize != uploadSize)
    {
      rgbaData.reset(new unsigned char[uploadSize]);
      this->Internals->TextureUploadDataSize = uploadSize;
    }
    const unsigned char* src = sourceSnapshot.get();
    unsigned char* dst = rgbaData.get();
    switch (numComponents)
    {
      case 1:
        for (size_t i = 0; i < pixelCount; ++i)
        {
          const unsigned char v = src[i];
          dst[0] = v;
          dst[1] = v;
          dst[2] = v;
          dst[3] = 255;
          dst += 4;
        }
        break;
      case 2:
        for (size_t i = 0; i < pixelCount; ++i)
        {
          dst[0] = src[0];
          dst[1] = src[0];
          dst[2] = src[0];
          dst[3] = src[1];
          src += 2;
          dst += 4;
        }
        break;
      case 3:
        for (size_t i = 0; i < pixelCount; ++i)
        {
          dst[0] = src[0];
          dst[1] = src[1];
          dst[2] = src[2];
          dst[3] = 255;
          src += 3;
          dst += 4;
        }
        break;
      default:
        for (size_t i = 0; i < pixelCount; ++i)
        {
          dst[0] = dst[1] = dst[2] = dst[3] = 255;
          dst += 4;
        }
        break;
    }
    uploadData = rgbaData.get();
  }

  MTLRegion region = MTLRegionMake2D(0, 0, width, height);
  [this->Internals->ActorTexture replaceRegion:region
                                mipmapLevel:0
                                  withBytes:uploadData
                                bytesPerRow:rowBytes];
  vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_TEXTURE_UPLOADS, 1);
  vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_TEXTURE_UPLOAD_BYTES, rowBytes * height);

  if (!this->Internals->ActorSampler || this->Internals->CachedTextureWrap != wrap)
  {
    MTLSamplerDescriptor* samplerDesc = [[MTLSamplerDescriptor alloc] init];
    MTLSamplerAddressMode addrMode = MTLSamplerAddressModeClampToEdge;
    switch (wrap)
    {
      case vtkTexture::ClampToEdge:
        addrMode = MTLSamplerAddressModeClampToEdge;
        break;
      case vtkTexture::Repeat:
        addrMode = MTLSamplerAddressModeRepeat;
        break;
      case vtkTexture::MirroredRepeat:
        addrMode = MTLSamplerAddressModeMirrorRepeat;
        break;
      case vtkTexture::ClampToBorder:
        addrMode = MTLSamplerAddressModeClampToEdge;
        break;
      default:
        addrMode = MTLSamplerAddressModeClampToEdge;
        break;
    }
    samplerDesc.sAddressMode = addrMode;
    samplerDesc.tAddressMode = addrMode;
    samplerDesc.minFilter = MTLSamplerMinMagFilterLinear;
    samplerDesc.magFilter = MTLSamplerMinMagFilterLinear;
    id<MTLSamplerState> newSampler = [device newSamplerStateWithDescriptor:samplerDesc];
    vtkMetalMRC::AssignConsumed(this->Internals->ActorSampler, newSampler);
    [samplerDesc release];
    this->Internals->CachedTextureWrap = wrap;
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::SetOverridePropId(uint32_t zeroBasedPropId)
{
  this->Internals->HasOverridePropId = true;
  this->Internals->OverridePropId = zeroBasedPropId;
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::SetOverridePropIdToNone()
{
  // UINT32_MAX is the explicit no-pick sentinel. The shader maps it to 0.
  this->Internals->HasOverridePropId = true;
  this->Internals->OverridePropId = UINT32_MAX;
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::ClearOverridePropId()
{
  this->Internals->HasOverridePropId = false;
  this->Internals->OverridePropId = 0;
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::SetOverrideCompositeIndex(uint32_t compositeIndex)
{
  this->Internals->HasOverrideCompositeIndex = true;
  this->Internals->OverrideCompositeIndex = compositeIndex;
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::ClearOverrideCompositeIndex()
{
  this->Internals->HasOverrideCompositeIndex = false;
  this->Internals->OverrideCompositeIndex = 0;
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::SetBlockTexture(vtkTexture* texture)
{
  if (this->Internals->BlockTexture == texture)
  {
    return;
  }

  this->Internals->BlockTexture = texture;

  // Force the next UpdateActorTexture to re-examine the texture (the mtime
  // cache key may match between two different texture objects, so invalidate
  // explicitly). The bundle rebuild happens inside UpdateActorTexture when it
  // detects the change.
  this->Internals->CachedTextureMTime = 0;
  this->Internals->InvalidateRenderBundle();
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::SetBatchVisualOverride(
    bool overrideColor,
    const double color[3],
    bool overrideOpacity,
    double opacity)
{
  bool changed = false;

  if (this->Internals->UseBatchColor != overrideColor)
  {
    this->Internals->UseBatchColor = overrideColor;
    changed = true;
  }

  if (overrideColor)
  {
    for (int i = 0; i < 3; ++i)
    {
      if (this->Internals->BatchColor[i] != color[i])
      {
        this->Internals->BatchColor[i] = color[i];
        changed = true;
      }
    }
  }

  if (this->Internals->UseBatchOpacity != overrideOpacity)
  {
    this->Internals->UseBatchOpacity = overrideOpacity;
    changed = true;
  }

  if (overrideOpacity)
  {
    if (this->Internals->BatchOpacity != opacity)
    {
      this->Internals->BatchOpacity = opacity;
      changed = true;
    }
  }

  if (changed)
  {
    this->Internals->BatchOverrideMTime++;
    this->Internals->InvalidateRenderBundle();
    this->Modified();
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::ClearBatchVisualOverride()
{
  if (this->Internals->UseBatchColor || this->Internals->UseBatchOpacity)
  {
    this->Internals->UseBatchColor = false;
    this->Internals->UseBatchOpacity = false;
    this->Internals->BatchOverrideMTime++;
    this->Internals->InvalidateRenderBundle();
    this->Modified();
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::UpdatePickUniforms(vtkRenderer* ren, vtkActor* act)
{
  uint32_t propId = 0;
  uint32_t compositeIndex = 0;

  if (this->Internals->HasOverridePropId && this->Internals->OverridePropId == UINT32_MAX)
  {
    // Explicit no-pick sentinel (shader maps UINT32_MAX + 1 to 0).
    propId = UINT32_MAX;
  }
  else if (vtkMetalHardwareSelector* sel =
      ren ? vtkMetalHardwareSelector::SafeDownCast(ren->GetSelector()) : nullptr)
  {
    // Per-render prop ID: the prop's index in the selector's visible PropArray.
    int id = sel->GetPropID(act);
    if (id >= 0)
    {
      propId = static_cast<uint32_t>(id);
    }
    else
    {
      // Defensive: an actor rendered outside the selector's PropArray (e.g. a
      // multi-renderer configuration) would otherwise resolve to PropArray[0].
      propId = UINT32_MAX;
    }
  }
  else if (this->Internals->HasOverridePropId)
  {
    propId = this->Internals->OverridePropId;
  }

  if (this->Internals->HasOverrideCompositeIndex)
  {
    compositeIndex = this->Internals->OverrideCompositeIndex;
  }

  if (this->Internals->PropIdBuffer)
  {
    PickIds ids = { propId, compositeIndex };
    memcpy([this->Internals->PropIdBuffer contents], &ids, sizeof(PickIds));
  }
}

//------------------------------------------------------------------------------
void vtkMetalPolyDataMapper::SetPropId(uint32_t propId)
{
  if (this->Internals->PropIdBuffer)
  {
    PickIds ids;
    memcpy(&ids, [this->Internals->PropIdBuffer contents], sizeof(PickIds));
    ids.PropId = propId;
    memcpy([this->Internals->PropIdBuffer contents], &ids, sizeof(PickIds));
  }
}

//------------------------------------------------------------------------------
uint32_t vtkMetalPolyDataMapper::GetOrCreatePropId(vtkActor* act)
{
  // DEPRECATED: Prop IDs are assigned per-render by the hardware selector.
  // This function returns 0 and should not be called externally.
  (void)act;
  vtkWarningMacro(<< "GetOrCreatePropId is deprecated. "
                  << "Prop IDs are assigned per-render during selection passes.");
  return 0;
}

VTK_ABI_NAMESPACE_END
