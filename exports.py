"""Generate Win64 entrypoints for Gravel's Vulkan 1.0 imports from vk.xml."""
import sys
from xml.etree import ElementTree

registry = ElementTree.parse(sys.argv[1])


def vulkan(element):
    return 'vulkan' in element.get('api', 'vulkan').split(',')


features = [f for f in registry.findall('feature') if f.get('number') == '1.0' and vulkan(f)]
features += [e for e in registry.findall('extensions/extension')
             if e.get('name') in ('VK_KHR_surface', 'VK_KHR_swapchain')]
commands = {c.get('name') for f in features for c in f.findall('require/command') if vulkan(c)}
custom = {'vkCreateInstance', 'vkCreateDevice', 'vkDestroyDevice', 'vkEnumerateInstanceExtensionProperties',
          'vkAllocateMemory', 'vkFreeMemory', 'vkMapMemory', 'vkUnmapMemory',
          'vkInvalidateMappedMemoryRanges',
          'vkCreateBuffer', 'vkDestroyBuffer', 'vkGetBufferMemoryRequirements', 'vkBindBufferMemory',
          'vkAllocateDescriptorSets', 'vkFreeDescriptorSets', 'vkResetDescriptorPool', 'vkDestroyDescriptorPool',
          'vkGetDeviceProcAddr', 'vkGetInstanceProcAddr', 'vkCreateWin32SurfaceKHR',
          'vkCreateDebugReportCallbackEXT', 'vkDestroyDebugReportCallbackEXT',
          'vkCreateImage', 'vkDestroyImage', 'vkBindImageMemory', 'vkCmdCopyBufferToImage',
          'vkCmdWriteTimestamp', 'vkCmdPipelineBarrier', 'vkCmdClearColorImage',
          'vkCmdBeginRenderPass', 'vkCmdEndRenderPass', 'vkQueueSubmit',
          'vkCreateSwapchainKHR', 'vkGetSwapchainImagesKHR', 'vkDestroySwapchainKHR',
          'vkAcquireNextImageKHR', 'vkQueuePresentKHR', 'vkCmdCopyImage', 'vkCmdSetViewport',
          'vkCreateImageView', 'vkDestroyImageView', 'vkUpdateDescriptorSets',
          'vkCreateRenderPass', 'vkDestroyRenderPass', 'vkCreateFramebuffer', 'vkDestroyFramebuffer',
          'vkCmdBindDescriptorSets', 'vkCmdDispatch', 'vkCmdFillBuffer', 'vkCreateGraphicsPipelines'}
written = set(custom)
for cmd in registry.findall('commands/command'):
    name = cmd.findtext('proto/name')
    if name not in commands or name in written or not vulkan(cmd):
        continue
    result = cmd.findtext('proto/type')
    params = [p for p in cmd.findall('param') if vulkan(p)]
    signature = ', '.join(''.join(p.itertext()).strip() for p in params)
    args = [p.findtext('name') for p in params]
    print(f'static {result} WIN win_{name}({signature}) {{')
    if name.startswith('vkCmdDraw') or name in ('vkCmdClearAttachments', 'vkCmdNextSubpass',
                                                 'vkCmdExecuteCommands', 'vkCmdBeginQuery'):
        print('  beginPendingPass(commandBuffer);')
    if 'pAllocator' in args:
        print('  requireDefaultAllocator(pAllocator);')
    print(f'  return {name}({", ".join(args)});\n}}')
    written.add(name)
if not commands <= written or len(commands) < 147:
    raise ValueError(f'Incomplete Vulkan registry: {commands - written}')
print('static const Export exports[] = {')
for name in sorted(written):
    print(f'  {{0, "{name}", reinterpret_cast<Proc>(win_{name})}},')
print('  {}\n};')
