#pragma once
// Between the bridge (C++17, calls libvulkan) and gravel-enhance.so (C++20, calls through volk).
// Every function is called on UE's one RHI thread unless noted. Nothing here throws. A module that fails
// says why once on stderr, then returns false, and the bridge leaves UE's own picture alone.
#include <vulkan/vulkan.h>
#include <cstdint>

#define GRAVEL_API __attribute__((visibility("default")))

namespace gravel {
struct Picture {
  VkImage image;
  VkImageView view;
  VkFormat format;
  VkExtent2D size;       // Of the whole image. UE may use only a part of it, see SceneInputs::rect.
  VkImageLayout layout;  // Now, and again when the call returns.
};

enum class Scaler : uint32_t { Off, Fsr3, Fsr4, Fsr4Lite };
enum class Occlusion : uint32_t { Game, Cortao, Traced };
struct Options {
  Scaler scaler;
  uint32_t generated;    // Images between two rendered ones: 0, 1 or 2.
  Occlusion occlusion;
  bool antiLag, tracedShadows;
};
// What this device can do. Filled once by open().
struct Abilities { bool fsr3, fsr4, generation, antiLag, cortao, rays; };

// core.cpp. After vkCreateDevice, before anything else.
GRAVEL_API Abilities open(VkInstance, VkPhysicalDevice, VkDevice, uint32_t queueFamily);
GRAVEL_API void close();                     // Before vkDestroyDevice. Waits for the device.
GRAVEL_API bool framePresented(VkQueue);     // After every present: ends the frame, frees what the GPU is done with.
// Every queue operation of the bridge goes through these. The presenter's thread shares the queue.
GRAVEL_API VkResult submit(VkQueue, uint32_t count, const VkSubmitInfo*, VkFence);
GRAVEL_API VkResult waitIdle(VkDevice);

// inputs.cpp. Right after UE's temporal AA pass has ended, outside a render pass.
struct SceneInputs {
  Picture depth;                 // Scene D32S8, a depth-only view.
  Picture velocity;              // R16G16_UNORM, zero where nothing moved on its own.
  VkDescriptorBufferInfo view;   // UE's View block as the TAA pass had it, at least 114 rows.
  const float* rows;             // The same block for the CPU, readable for 28 rows.
  VkRect2D rect;                 // The part of the images that was rendered.
  bool cut;                      // Nothing before this frame belongs to it.
};
struct Prepared {
  Picture depth;                 // R32_SFLOAT, rect.extent, 0 is near.
  Picture motion;                // R16G16_SFLOAT, UV from this frame to the one before, every pixel.
  float jitterX, jitterY;        // Pixels, as FSR wants them.
  float nearPlane, farPlane, verticalFov;  // Metres, radians.
  uint64_t serial;               // One more per prepared frame.
  bool reset;
};
GRAVEL_API bool prepare(VkCommandBuffer, const SceneInputs&, Prepared&);

namespace upscaler {
// Two places. At 100 %: colour = scene colour before TAA, target = UE's TAA output, both linear, encoded = false.
// Below: colour = UE's finished picture before the interface, still jittered, target = UE's back buffer, encoded = true.
// Creates or replaces its contexts when the scaler or a size changes, which takes a noticeable moment.
GRAVEL_API bool record(VkCommandBuffer, Scaler, const Prepared&, const Picture& color, const VkRect2D& rect,
                       const Picture& target, bool encoded);
GRAVEL_API void close();         // The device is idle.
}

namespace presenter {
// UE sees three images of ours instead of the swapchain's, so any number of real ones can be behind them.
GRAVEL_API VkResult create(const VkSwapchainCreateInfoKHR*, VkSwapchainKHR*, float displayHz);
GRAVEL_API VkResult images(VkSwapchainKHR, uint32_t* count, VkImage*);
GRAVEL_API VkResult acquire(VkQueue, VkSwapchainKHR, VkSemaphore, VkFence, uint32_t* index);
GRAVEL_API VkResult present(VkQueue, const VkPresentInfoKHR*);
GRAVEL_API void destroy(VkSwapchainKHR);
// Once per frame, before present(): how many images the options ask for between two rendered ones. With 0 the real
// chain is as long as UE's and UE waits where it would without us. A change replaces only the real chain.
GRAVEL_API void expect(uint32_t generated);
// A submit that the presenter holds back has not signalled its fence yet, so UE's fence calls go through here.
GRAVEL_API VkResult fenceStatus(VkDevice, VkFence);
GRAVEL_API VkResult waitFences(VkDevice, uint32_t count, const VkFence*, VkBool32 all, uint64_t timeout);
// Before UE resets or destroys fences: acquire() can have signalled one without the driver knowing.
GRAVEL_API void forgetFences(uint32_t count, const VkFence*);
GRAVEL_API bool owns(VkImage);   // One of the three. UE's PRESENT_SRC layout for it becomes TRANSFER_SRC.
// Before the first interface draw of a frame, outside a render pass: keep the picture without the interface,
// and generate up to `generated` images before the present of this frame. Without this call: none.
GRAVEL_API bool withoutInterface(VkCommandBuffer, const Prepared&, const Picture& backBuffer, uint32_t generated);
}

namespace latency {
GRAVEL_API void enable(bool);
GRAVEL_API void sampleInput();   // Game thread, right before UE empties its message queue.
GRAVEL_API void beforePresent(); // RHI thread.
}

namespace occlusion {
// UE's final R8 ambient occlusion, after UE wrote it. Overwrites it. View: as in SceneInputs, 114 rows.
GRAVEL_API bool cortao(VkCommandBuffer, const Picture& depth, const Picture& normals, VkDescriptorBufferInfo view,
                       const VkRect2D& rect, const Picture& target);
}

namespace rays {
// One of UE's indexed draws, as it was recorded.
struct Draw {
  VkPipeline pipeline;
  VkBuffer indices;
  VkDeviceSize indexOffset;
  bool wide;                                 // 32-bit indices.
  const VkBuffer* streams;                   // The bound vertex buffers from binding 0 on.
  const VkDeviceSize* offsets;
  uint32_t streamCount;
  const VkDescriptorBufferInfo* uniforms;    // The uniform buffers of set 0, by binding. As the driver got them.
  uint32_t uniformCount;
  const VkDescriptorSet* sets;               // From set 0 on.
  uint32_t setCount;
  uint32_t count, instances, firstIndex, firstInstance;
  int32_t vertexOffset;
};
// Whatever UE creates and destroys. From any thread. forget() comes before the driver destroys it. All of this only takes
// notes, so that rays can be switched on at any time. Nothing reaches the GPU before the first draw().
GRAVEL_API void shader(VkShaderModule, const VkShaderModuleCreateInfo&);
GRAVEL_API bool forget(VkShaderModule);    // True: keep it, it is the module's to destroy from now on.
GRAVEL_API void layout(VkPipelineLayout, const VkPipelineLayoutCreateInfo&);
GRAVEL_API void forget(VkPipelineLayout);
GRAVEL_API bool pipeline(VkPipeline, const VkGraphicsPipelineCreateInfo&);  // True: draw() wants the draws with it.
GRAVEL_API void forget(VkPipeline);
GRAVEL_API void buffer(VkBuffer, const VkBufferCreateInfo&);  // With the usages that the bridge added.
GRAVEL_API void forget(VkBuffer);
GRAVEL_API void written(VkBuffer, VkDeviceSize offset, VkDeviceSize bytes);  // By a copy that UE records.
// Right after UE's own draw, inside its render pass. True: the bound pipeline and sets are no longer UE's.
GRAVEL_API bool draw(VkCommandBuffer, const Draw&);
// Between two frames, when nobody wants rays any more: gives their memory back. The next draw() takes it again.
GRAVEL_API void rest();
// After the last pass of the base pass, outside a render pass, on the command buffer of the draws.
GRAVEL_API bool build(VkCommandBuffer);
// Then, with GRAVEL_RAYS=check: compares the scene with UE's depth and logs how much agrees.
GRAVEL_API bool inspect(VkCommandBuffer, const Picture& depth, const VkRect2D& rect);
GRAVEL_API bool occlusion(VkCommandBuffer, const Picture& depth, const Picture& normals, const VkRect2D& rect,
                          const Picture& target); // As cortao(), from this frame's build(). Makes its own views.
// Contact shadows of the sun, before its light is drawn. Only darkens the blue channel of UE's shadow mask. toSun: length 1.
GRAVEL_API bool shadows(VkCommandBuffer, const Picture& depth, const Picture& mask, const float (&toSun)[3], const VkRect2D& rect);
GRAVEL_API void close();         // The device is idle.
}
} // namespace gravel
