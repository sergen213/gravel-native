#include <spirv-tools/libspirv.h>
#include <spirv/unified1/spirv.hpp>
#include <vkd3d_shader.h>
#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "The shader stream uses little-endian words");

template<class T>
static auto scoped(T* value, void (*release)(T*)) {
  return std::unique_ptr<T, decltype(release)>(value, release);
}

static void checkShader(const char* stage, int result, char* messages) {
  auto cleanup = scoped(messages, vkd3d_shader_free_messages);
  if (result < 0)
    throw std::runtime_error(std::string(stage) + " failed (" + std::to_string(result) + ")" +
                             (messages ? ": " + std::string(messages) : ""));
}

static VkDescriptorType descriptorType(const vkd3d_shader_descriptor_info& d) {
  const bool buffer = d.resource_type == VKD3D_SHADER_RESOURCE_BUFFER;
  switch (d.type) {
    case VKD3D_SHADER_DESCRIPTOR_TYPE_CBV: return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    case VKD3D_SHADER_DESCRIPTOR_TYPE_SRV:
      // Gravel pools only combined images. OpTypeImage uses the image half;
      // UE supplies a default sampler and the shader reads its separate sN.
      return buffer ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    case VKD3D_SHADER_DESCRIPTOR_TYPE_UAV:
      return buffer ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    case VKD3D_SHADER_DESCRIPTOR_TYPE_SAMPLER: return VK_DESCRIPTOR_TYPE_SAMPLER;
    default: throw std::runtime_error("unknown descriptor type");
  }
}

static void writeBytes(const void* data, size_t size) {
  if (std::fwrite(data, 1, size, stdout) != size) throw std::runtime_error("output write failed");
}

// UE vertex declarations use ATTRIBUTE indices, not the packed DXBC registers.
// Only change input locations: output registers still link to the next stage.
static std::vector<uint32_t> vertexLocations(const vkd3d_shader_signature& input,
                                              const vkd3d_shader_code& code) {
  uint32_t attributes[16]{};
  unsigned mask = 0;
  bool remap = false;
  for (unsigned i = 0; i < input.element_count; ++i) {
    const auto& e = input.elements[i];
    if (e.sysval_semantic != VKD3D_SHADER_SV_NONE) continue;
    if (e.register_index >= 16 || e.semantic_index >= 16 || (mask & (1u << e.register_index)))
      throw std::runtime_error("unsupported vertex input register");
    mask |= 1u << e.register_index;
    attributes[e.register_index] = e.semantic_index;
    remap |= e.semantic_index != e.register_index;
  }
  if (!remap) return {};

  auto* words = static_cast<const uint32_t*>(code.code);
  std::vector<uint32_t> result(words, words + code.size / 4);
  std::vector<std::pair<uint32_t, size_t>> locations;
  for (size_t i = 5; i < result.size();) {
    unsigned count = result[i] >> spv::WordCountShift;
    unsigned op = result[i] & spv::OpCodeMask;
    if (!count || count > result.size() - i) throw std::runtime_error("invalid SPIR-V instruction");
    if (op == spv::OpFunction) break;
    if (op == spv::OpDecorate && count == 4 && result[i + 2] == spv::DecorationLocation)
      locations.emplace_back(result[i + 1], i + 3);
    if (op == spv::OpVariable && count >= 4 && result[i + 3] == spv::StorageClassInput) {
      for (auto [id, pos] : locations) {
        if (id != result[i + 2]) continue;
        uint32_t reg = result[pos];
        if (reg >= 16 || !(mask & (1u << reg))) throw std::runtime_error("unknown vertex location");
        result[pos] = attributes[reg];
      }
    }
    i += count;
  }
  return result;
}

static void compile(spv_context validator, vkd3d_shader_code source, uint32_t set) {
  const vkd3d_shader_compile_option option{VKD3D_SHADER_COMPILE_OPTION_BUFFER_UAV,
                                         VKD3D_SHADER_COMPILE_OPTION_BUFFER_UAV_STORAGE_TEXEL_BUFFER};
  vkd3d_shader_scan_descriptor_info scan{};
  scan.type = VKD3D_SHADER_STRUCTURE_TYPE_SCAN_DESCRIPTOR_INFO;
  vkd3d_shader_scan_signature_info signature{};
  signature.type = VKD3D_SHADER_STRUCTURE_TYPE_SCAN_SIGNATURE_INFO;
  if (!set) scan.next = &signature;
  vkd3d_shader_compile_info info{};
  info.type = VKD3D_SHADER_STRUCTURE_TYPE_COMPILE_INFO;
  info.next = &scan;
  info.source = source;
  info.source_type = VKD3D_SHADER_SOURCE_DXBC_TPF;
  info.target_type = VKD3D_SHADER_TARGET_SPIRV_BINARY;
  info.options = &option;
  info.option_count = 1;
  info.log_level = VKD3D_SHADER_LOG_ERROR;
  char* messages = nullptr;
  int result = vkd3d_shader_scan(&info, &messages);
  checkShader("DXBC scan", result, messages);
  auto releaseScan = scoped(&scan, vkd3d_shader_free_scan_descriptor_info);
  auto releaseSignature = scoped(&signature, vkd3d_shader_free_scan_signature_info);

  // The API orders SRV, UAV, CBV, sampler; the stream puts CBV first.
  auto rank = [](auto type) { return type == VKD3D_SHADER_DESCRIPTOR_TYPE_CBV ? -1 : int(type); };
  auto* descriptors = scan.descriptors;
  if (scan.descriptor_count > 1)
    std::sort(descriptors, descriptors + scan.descriptor_count, [rank](const auto& a, const auto& b) {
      return a.type == b.type ? a.register_index < b.register_index : rank(a.type) < rank(b.type);
    });

  std::vector<vkd3d_shader_resource_binding> bindings;
  std::vector<vkd3d_shader_uav_counter_binding> counters;
  bindings.reserve(scan.descriptor_count);
  for (uint32_t i = 0; i < scan.descriptor_count; ++i) {
    const auto& d = descriptors[i];
    if (d.register_space || d.count != 1)
      throw std::runtime_error("unsupported descriptor space or array at binding " + std::to_string(i));
    if (d.flags & VKD3D_SHADER_DESCRIPTOR_INFO_FLAG_UAV_COUNTER) {
      uint32_t slot = scan.descriptor_count + uint32_t(counters.size());
      counters.push_back({0, d.register_index, VKD3D_SHADER_VISIBILITY_ALL, {set, slot, 1}, 0});
    }
    if (i && d.type == descriptors[i - 1].type && d.register_index == descriptors[i - 1].register_index)
      throw std::runtime_error("duplicate descriptor at binding " + std::to_string(i));
    unsigned flags = 0;
    if (d.resource_type != VKD3D_SHADER_RESOURCE_NONE)
      flags = d.resource_type == VKD3D_SHADER_RESOURCE_BUFFER ? VKD3D_SHADER_BINDING_FLAG_BUFFER
                                                             : VKD3D_SHADER_BINDING_FLAG_IMAGE;
    bindings.push_back({d.type, 0, d.register_index, VKD3D_SHADER_VISIBILITY_ALL, flags, {set, i, 1}});
  }

  vkd3d_shader_spirv_target_info target{};
  target.type = VKD3D_SHADER_STRUCTURE_TYPE_SPIRV_TARGET_INFO;
  target.environment = VKD3D_SHADER_SPIRV_ENVIRONMENT_VULKAN_1_0;
  vkd3d_shader_interface_info mapping{};
  mapping.type = VKD3D_SHADER_STRUCTURE_TYPE_INTERFACE_INFO;
  mapping.next = &target;
  mapping.bindings = bindings.data();
  mapping.binding_count = scan.descriptor_count;
  mapping.uav_counters = counters.data();
  mapping.uav_counter_count = uint32_t(counters.size());
  info.next = &mapping;
  vkd3d_shader_code spirv{};
  messages = nullptr;
  result = vkd3d_shader_compile(&info, &spirv, &messages);
  checkShader("SPIR-V compilation", result, messages);
  auto releaseCode = scoped(&spirv, vkd3d_shader_free_shader_code);
  if (!spirv.size || spirv.size > UINT32_MAX || spirv.size % sizeof(uint32_t))
    throw std::runtime_error("invalid SPIR-V byte count");

  auto remapped = vertexLocations(signature.input, spirv);
  auto* words = remapped.empty() ? static_cast<const uint32_t*>(spirv.code) : remapped.data();
  spv_diagnostic diagnostic = nullptr;
  auto status = spvValidateBinary(validator, words, spirv.size / sizeof(uint32_t), &diagnostic);
  auto releaseDiagnostic = scoped(diagnostic, spvDiagnosticDestroy);
  if (status != SPV_SUCCESS)
    throw std::runtime_error(std::string("Vulkan 1.0 validation failed: ") +
                             (diagnostic ? diagnostic->error : std::to_string(status)));

  const uint32_t header[] = {uint32_t(spirv.size), scan.descriptor_count + mapping.uav_counter_count};
  writeBytes(header, sizeof(header));
  for (uint32_t i = 0; i < scan.descriptor_count; ++i) {
    const auto& d = descriptors[i];
    const uint32_t row[] = {d.type, d.register_index, d.resource_type, d.flags, descriptorType(d)};
    writeBytes(row, sizeof(row));
  }
  for (const auto& counter : counters) {
    const uint32_t row[] = {VKD3D_SHADER_DESCRIPTOR_TYPE_UAV, counter.register_index,
        VKD3D_SHADER_RESOURCE_BUFFER, VKD3D_SHADER_DESCRIPTOR_INFO_FLAG_UAV_COUNTER,
        VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER};
    writeBytes(row, sizeof(row));
  }
  writeBytes(words, spirv.size);
  if (std::fflush(stdout)) throw std::runtime_error("output flush failed");
}

int main(int argc, char**) {
  // Any argument: what prepare.py tells converters apart by.
  if (argc > 1) return std::printf("%s\n%s\n", vkd3d_shader_get_version(nullptr, nullptr), spvSoftwareVersionString()) < 0;
  auto validator = scoped(spvContextCreate(SPV_ENV_VULKAN_1_0), spvContextDestroy);
  if (!validator) {
    std::fprintf(stderr, "cannot initialize Vulkan 1.0 validator\n");
    return 1;
  }
  size_t record = 1;
  try {
    for (;; ++record) {
      uint32_t header[2];
      size_t n = std::fread(header, 1, sizeof(header), stdin);
      if (!n && std::feof(stdin) && !std::ferror(stdin)) return 0;
      if (n != sizeof(header)) throw std::runtime_error("incomplete input header");
      const auto [size, set] = header;
      if (!size || size > (16u << 20) || set > 4) throw std::runtime_error("invalid DXBC size or descriptor set");
      std::unique_ptr<uint8_t[]> dxbc(new uint8_t[size]);
      if (std::fread(dxbc.get(), 1, size, stdin) != size) throw std::runtime_error("incomplete DXBC");
      compile(validator.get(), {dxbc.get(), size}, set);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "shader record %zu: %s\n", record, error.what());
    return 1;
  }
}
