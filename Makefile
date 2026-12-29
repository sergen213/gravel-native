CXXFLAGS ?= -O2 -g
CXXFLAGS += -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Ibuild -ffile-prefix-map=$(CURDIR)=.
# GCC 13 believes that __tls_get_addr keeps rdi and rsi in ms_abi functions, and then locks a mutex at a random address.
# The bridge is always preloaded, so its thread locals need no call at all.
TLS = -ftls-model=initial-exec
VK_XML ?= /usr/share/vulkan/registry/vk.xml

all: build/gravel-vulkan.so build/check enhance

build/exports.inc: exports.py $(VK_XML)
	mkdir -p build
	python3 $< $(VK_XML) > $@.tmp && mv $@.tmp $@

BRIDGE = vulkan.cpp stages.inc vertex.inc winding.inc storage.inc ring.inc uniforms.inc race_sample.inc depth.inc particles.inc blur.inc compute.inc \
         cubes.inc targets.inc readback.inc presentation.inc timestamps.inc mips.inc frame.inc options.inc build/exports.inc \
         enhance/enhance.hpp enhance/library.hpp enhance/device.hpp enhance/rays/functions.hpp enhance/rays/hooks.inc

build/weather_vert.inc: weather.vert
	mkdir -p build
	glslangValidator -V --vn weatherVert $< -o $@.tmp && mv $@.tmp $@

build/weather_frag.inc: weather.frag
	mkdir -p build
	glslangValidator -V --vn weatherFrag $< -o $@.tmp && mv $@.tmp $@

build/weather_pass.o: weather_pass.cpp weather.hpp build/weather_vert.inc build/weather_frag.inc
	$(CXX) $(CXXFLAGS) -fPIC $(TLS) -fvisibility=hidden -c $< -o $@

build/weather_timeline.o: weather_timeline.cpp weather.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -fPIC $(TLS) -fvisibility=hidden -c $< -o $@

WEATHER = build/weather_pass.o build/weather_timeline.o

build/check_weather: check_weather.cpp weather.hpp $(WEATHER)
	$(CXX) $(CXXFLAGS) -UNDEBUG $< $(WEATHER) -lvulkan -o $@

build/timeline-check.so: check_timeline.cpp weather.hpp build/weather_timeline.o
	$(CXX) $(CXXFLAGS) -shared -fPIC $< build/weather_timeline.o -o $@

build/gravel-vulkan.so: eon.cpp $(BRIDGE) weather_bridge.inc enhance/latency/peek.inc weather.hpp $(WEATHER)
	$(CXX) $(CXXFLAGS) -shared -fPIC $(TLS) -fvisibility=hidden -Wl,-z,defs $< $(WEATHER) -lvulkan -o $@

build/check_uniforms_spv.inc: check_uniforms.comp
	mkdir -p build
	glslangValidator -V --vn checkUniformShader $< -o $@.tmp && mv $@.tmp $@

build/check: check.cpp check_uniforms.inc build/check_uniforms_spv.inc $(BRIDGE) weather.hpp $(WEATHER)
	$(CXX) $(CXXFLAGS) -UNDEBUG $< $(WEATHER) -lvulkan -lX11 -o $@

# Frames recorded the way UE does, with every option of frame.inc. Needs `make enhance` and a graphics card.
FRAME_VERTEX = toneVertex postVertex slateVertex
build/check_frame_shaders.inc: check_frame.glsl
	mkdir -p build
	( kind=0; for name in $(FRAME_VERTEX); do kind=$$((kind + 1)); \
	    glslangValidator -V --quiet -S vert -DVERTEX -DKIND=$$kind --vn $$name -o $@.one $< && cat $@.one || exit; done; \
	  for name in 'taaFragment=vec4(1,0,0,1)' 'sceneFragment=vec4(0,0.25,0,1)' 'slateFragment=vec4(0,0,1,1)' 'upscaleFragment=vec4(0,0,1,0)' 'aoFragment=vec4(0)'; do \
	    glslangValidator -V --quiet -S frag "-DCOLOR=$${name#*=}" --vn $${name%%=*} -o $@.one $< && cat $@.one || exit; done ) > $@.tmp
	rm $@.one && mv $@.tmp $@

build/check_frame: check_frame.cpp build/check_frame_shaders.inc $(BRIDGE) weather.hpp $(WEATHER)
	$(CXX) $(CXXFLAGS) -UNDEBUG $< $(WEATHER) -lvulkan -o $@

# Offline only: the bridge and game never link the shader compiler.
COMPILER_PREFIX ?= $(CURDIR)/build/compiler/usr
build/compile: compile.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -I$(COMPILER_PREFIX)/include/vkd3d $< \
	  -L$(COMPILER_PREFIX)/lib -Wl,-rpath,'$$ORIGIN/compiler/usr/lib' \
	  -lvkd3d-shader -lSPIRV-Tools-shared -o $@

# The bridge looks for it next to itself. Without it, or with GRAVEL_ENHANCE=0, it runs as before.
# The first build needs the sources named in enhance/CMakeLists.txt. `make build/gravel-vulkan.so` goes without.
enhance:
	cmake -S enhance -B build/enhance -G 'Unix Makefiles'
	+$(MAKE) -C build/enhance enhance
	cp build/enhance/gravel-enhance.so build/gravel-enhance.so.tmp && mv build/gravel-enhance.so.tmp build/gravel-enhance.so

.PHONY: all enhance
