// Persistent Headless macOS VST3 Instrument Oracle Daemon for `simulacrum-foundry`.
//
// Modes:
//   1. Inspect native state format & classes (read-only):
//        simulacrum-vst3-daemon --inspect "/Library/Audio/Plug-Ins/VST3/Serum.vst3" [optional_raw_state_chunk_file]
//   2. Persistent high-speed binary stdin/stdout render daemon:
//        simulacrum-vst3-daemon --daemon "/Library/Audio/Plug-Ins/VST3/Serum.vst3" [sample_rate]
//
// Binary Protocol (little-endian over stdin -> stdout):
//   Request Op 1 (LOAD_STATE):
//     u8 op = 1, u32 state_len, [u8; state_len] raw_component_state_bytes
//     Response: u8 status (1 = ok, 0 = error), u32 msg_len, [u8; msg_len] error_if_any
//   Request Op 2 (RENDER):
//     u8 op = 2, f32 sample_rate, f32 bpm, u32 total_frames, u32 num_events,
//     num_events * { u32 frame, u8 status, u8 data1, u8 data2, u8 pad }
//     Response: u8 status (1 = ok, 0 = error), u32 frames_returned (or err_len),
//     if ok: [f32; frames] left, [f32; frames] right
//   Request Op 9 (QUIT):
//     u8 op = 9 -> clean exit 0

#include "pluginterfaces/base/ibstream.h"
#include "pluginterfaces/base/ipluginbase.h"
#include "pluginterfaces/vst/ivstaudioprocessor.h"
#include "pluginterfaces/vst/ivstcomponent.h"
#include "pluginterfaces/vst/ivsteditcontroller.h"
#include "pluginterfaces/vst/ivstevents.h"
#include "pluginterfaces/vst/ivstmidicontrollers.h"
#include "pluginterfaces/vst/ivstparameterchanges.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"
#include "public.sdk/source/common/memorystream.h"
#include "public.sdk/source/vst/hosting/eventlist.h"
#include "public.sdk/source/vst/hosting/hostclasses.h"
#include "public.sdk/source/vst/hosting/parameterchanges.h"

#include <CoreFoundation/CoreFoundation.h>
#ifdef __OBJC__
#import <Cocoa/Cocoa.h>
#endif
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace Steinberg;
using namespace Steinberg::Vst;

namespace {

using BundleEntryFunc = bool (*)(CFBundleRef);
using BundleExitFunc = bool (*)();

class DummyComponentHandler final : public IComponentHandler {
public:
    struct PendingEdit {
        ParamID id;
        ParamValue val;
    };
    std::vector<PendingEdit> pending;
    IEditController* controller = nullptr;
    int32 restartFlags = 0;

    tresult PLUGIN_API beginEdit(ParamID) override { return kResultOk; }
    tresult PLUGIN_API performEdit(ParamID id, ParamValue val) override {
        pending.push_back({id, val});
        if (controller) controller->setParamNormalized(id, val);
        return kResultOk;
    }
    tresult PLUGIN_API endEdit(ParamID) override { return kResultOk; }
    tresult PLUGIN_API restartComponent(int32 flags) override {
        restartFlags |= flags;
        return kResultOk;
    }
    tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
        if (FUnknownPrivate::iidEqual(iid, IComponentHandler::iid) ||
            FUnknownPrivate::iidEqual(iid, FUnknown::iid)) {
            *obj = static_cast<IComponentHandler*>(this);
            return kResultOk;
        }
        *obj = nullptr;
        return kNoInterface;
    }
    uint32 PLUGIN_API addRef() override { return 1; }
    uint32 PLUGIN_API release() override { return 1; }
};

class EmptyParamChanges final : public IParameterChanges {
public:
    int32 PLUGIN_API getParameterCount() override { return 0; }
    IParamValueQueue* PLUGIN_API getParameterData(int32) override { return nullptr; }
    IParamValueQueue* PLUGIN_API addParameterData(const ParamID&, int32&) override { return nullptr; }
    tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
        if (FUnknownPrivate::iidEqual(iid, IParameterChanges::iid) ||
            FUnknownPrivate::iidEqual(iid, FUnknown::iid)) {
            *obj = static_cast<IParameterChanges*>(this);
            return kResultOk;
        }
        *obj = nullptr;
        return kNoInterface;
    }
    uint32 PLUGIN_API addRef() override { return 1; }
    uint32 PLUGIN_API release() override { return 1; }
};

struct RawMidiEv {
    uint32_t frame;
    uint8_t status;
    uint8_t data1;
    uint8_t data2;
    uint8_t pad;
};

static HostApplication* sharedHost() {
    static HostApplication* const h = new HostApplication();
    return h;
}

static void initHeadlessCocoa() {
#ifdef __OBJC__
    @autoreleasepool {
        NSApplication* app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyProhibited];
    }
#endif
}

static void pumpMainRunLoop(double seconds) {
#ifdef __OBJC__
    @autoreleasepool {
        NSDate* end = [NSDate dateWithTimeIntervalSinceNow:seconds];
        while ([end timeIntervalSinceNow] > 0.0) {
            NSEvent* ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                             untilDate:[NSDate dateWithTimeIntervalSinceNow:0.005]
                                                inMode:NSDefaultRunLoopMode
                                               dequeue:YES];
            if (ev) [NSApp sendEvent:ev];
            [[NSRunLoop mainRunLoop] runMode:NSDefaultRunLoopMode
                                  beforeDate:[NSDate dateWithTimeIntervalSinceNow:0.005]];
        }
    }
#else
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, seconds, false);
#endif
}

struct HostedVst3 {
    CFBundleRef bundle = nullptr;
    BundleExitFunc bundleExit = nullptr;
    IPtr<IPluginFactory> factory;
    IPtr<IComponent> component;
    IPtr<IAudioProcessor> processor;
    IPtr<IEditController> controller;
    IPtr<IConnectionPoint> compCP;
    IPtr<IConnectionPoint> ctrlCP;
    bool separateController = false;
    DummyComponentHandler handler;
    std::string className;
    uint8_t classCid[16]{};
    std::string pluginPath;
    bool isMassiveX = false;
    double sampleRate = 48000.0;
    int32 maxBlock = 256;
    int32 numInCh = 0;
    int32 numOutCh = 2;
    bool active = false;

    bool open(const std::string& path, double sr, std::string& err) {
        pluginPath = path;
        isMassiveX = (path.find("Massive X") != std::string::npos);
        sampleRate = sr;
        CFURLRef url = CFURLCreateFromFileSystemRepresentation(
            kCFAllocatorDefault,
            reinterpret_cast<const UInt8*>(path.c_str()),
            CFIndex(path.size()),
            true);
        if (!url) {
            err = "CFURLCreate failed";
            return false;
        }
        bundle = CFBundleCreate(kCFAllocatorDefault, url);
        CFRelease(url);
        CFErrorRef cfErr = nullptr;
        if (!bundle || !CFBundleLoadExecutableAndReturnError(bundle, &cfErr)) {
            err = "CFBundleLoadExecutable failed";
            if (cfErr) CFRelease(cfErr);
            return false;
        }
        auto fn = [&](const char* name) -> void* {
            CFStringRef s = CFStringCreateWithCString(kCFAllocatorDefault, name, kCFStringEncodingASCII);
            void* p = CFBundleGetFunctionPointerForName(bundle, s);
            CFRelease(s);
            return p;
        };
        auto entry = reinterpret_cast<BundleEntryFunc>(fn("bundleEntry"));
        bundleExit = reinterpret_cast<BundleExitFunc>(fn("bundleExit"));
        auto getFactory = reinterpret_cast<GetFactoryProc>(fn("GetPluginFactory"));
        if (!entry || !bundleExit || !getFactory) {
            err = "Missing bundleEntry/bundleExit/GetPluginFactory";
            return false;
        }
        if (!entry(bundle)) {
            err = "bundleEntry returned false";
            return false;
        }
        factory = owned(getFactory());
        if (!factory) {
            err = "GetPluginFactory returned null";
            return false;
        }

        const int32 nClasses = factory->countClasses();
        int32 chosen = -1;
        for (int32 i = 0; i < nClasses; ++i) {
            PClassInfo ci{};
            if (factory->getClassInfo(i, &ci) == kResultOk &&
                std::strcmp(ci.category, kVstAudioEffectClass) == 0) {
                chosen = i;
                className = ci.name;
                std::memcpy(classCid, ci.cid, 16);
                break;
            }
        }
        if (chosen < 0) {
            err = "No Audio Module Class found in VST3 factory";
            return false;
        }

        TUID cid;
        std::memcpy(cid, classCid, 16);
        IComponent* compRaw = nullptr;
        if (factory->createInstance(cid, IComponent::iid, reinterpret_cast<void**>(&compRaw)) != kResultOk || !compRaw) {
            err = "createInstance(IComponent) failed";
            return false;
        }
        component = owned(compRaw);
        if (component->initialize(static_cast<IHostApplication*>(sharedHost())) != kResultOk) {
            err = "IComponent::initialize failed";
            return false;
        }
        processor = FUnknownPtr<IAudioProcessor>(component);
        if (!processor) {
            err = "Component does not implement IAudioProcessor";
            return false;
        }

        TUID ctrlCid{};
        if (component->getControllerClassId(ctrlCid) == kResultOk && FUID::fromTUID(ctrlCid).isValid()) {
            IEditController* ec = nullptr;
            if (factory->createInstance(ctrlCid, IEditController::iid, reinterpret_cast<void**>(&ec)) == kResultOk && ec) {
                controller = owned(ec);
                separateController = true;
                if (controller->initialize(static_cast<IHostApplication*>(sharedHost())) != kResultOk) {
                    controller = nullptr;
                    separateController = false;
                }
            }
        }
        if (!controller) {
            controller = FUnknownPtr<IEditController>(component);
        }
        if (controller) {
            handler.controller = controller.get();
            controller->setComponentHandler(&handler);
            if (separateController) {
                FUnknownPtr<IConnectionPoint> a(component), b(controller);
                if (a && b) {
                    compCP = a;
                    ctrlCP = b;
                    a->connect(b);
                    b->connect(a);
                }
            }
            MemoryStream initStream;
            if (component->getState(&initStream) == kResultOk) {
                initStream.seek(0, IBStream::kIBSeekSet, nullptr);
                controller->setComponentState(&initStream);
            }
        }

        // JUCE placeholder setupProcessing before real prepare (required by several VST3 synths!)
        ProcessSetup preSetup{kRealtime, kSample32, 1024, 44100.0};
        processor->setupProcessing(preSetup);

        if (!prepare(sr, err)) return false;
        std::vector<RawMidiEv> noEv;
        std::vector<float> dl, dr;
        std::string derr;
        const int bootPasses = isMassiveX ? 20 : 2;
        const double bootPump = isMassiveX ? 0.05 : 0.005;
        for (int i = 0; i < bootPasses; ++i) {
            pumpMainRunLoop(bootPump);
            if (handler.restartFlags != 0) {
                handler.restartFlags = 0;
                prepare(sampleRate, derr);
            }
            renderInternal(sampleRate, 120.0, 256, noEv, dl, dr, derr, false);
        }
        return true;
    }

    bool prepare(double sr, std::string& err) {
        if (active) {
            processor->setProcessing(false);
            component->setActive(false);
            active = false;
        }
        sampleRate = sr;
        const int32 nIn = component->getBusCount(kAudio, kInput);
        const int32 nOut = component->getBusCount(kAudio, kOutput);
        const int32 nEvIn = component->getBusCount(kEvent, kInput);
        std::vector<SpeakerArrangement> inArr(std::max<int32>(1, nIn), SpeakerArr::kEmpty);
        std::vector<SpeakerArrangement> outArr(std::max<int32>(1, nOut), SpeakerArr::kEmpty);
        if (nIn > 0) inArr[0] = SpeakerArr::kStereo;
        if (nOut > 0) outArr[0] = SpeakerArr::kStereo;
        processor->setBusArrangements(nIn > 0 ? inArr.data() : nullptr, nIn,
                                      nOut > 0 ? outArr.data() : nullptr, nOut);
        for (int32 b = 1; b < nIn; ++b) component->activateBus(kAudio, kInput, b, false);
        for (int32 b = 1; b < nOut; ++b) component->activateBus(kAudio, kOutput, b, false);
        for (int32 b = 1; b < nEvIn; ++b) component->activateBus(kEvent, kInput, b, false);

        if (nIn > 0) {
            SpeakerArrangement a = 0;
            processor->getBusArrangement(kInput, 0, a);
            numInCh = SpeakerArr::getChannelCount(a);
            component->activateBus(kAudio, kInput, 0, true);
        } else {
            numInCh = 0;
        }
        if (nOut > 0) {
            SpeakerArrangement a = 0;
            processor->getBusArrangement(kOutput, 0, a);
            numOutCh = std::max<int32>(1, SpeakerArr::getChannelCount(a));
            component->activateBus(kAudio, kOutput, 0, true);
        }
        if (component->getBusCount(kEvent, kInput) > 0) {
            component->activateBus(kEvent, kInput, 0, true);
        }

        ProcessSetup setup{kRealtime, kSample32, maxBlock, sampleRate};
        if (processor->setupProcessing(setup) != kResultOk) {
            err = "IAudioProcessor::setupProcessing failed";
            return false;
        }
        if (component->setActive(true) != kResultOk) {
            err = "IComponent::setActive(true) failed";
            return false;
        }
        processor->setProcessing(true);
        active = true;
        pumpMainRunLoop(0.005);
        return true;
    }

    bool getComponentState(std::vector<uint8_t>& out) {
        MemoryStream s;
        if (component->getState(&s) != kResultOk) return false;
        const size_t n = static_cast<size_t>(s.getSize());
        out.resize(n);
        if (n > 0) std::memcpy(out.data(), s.getData(), n);
        return true;
    }

    bool setComponentState(const uint8_t* bytes, size_t len, std::string& err) {
        MemoryStream s(const_cast<uint8_t*>(bytes), static_cast<TSize>(len));
        tresult rc = component->setState(&s);
        tresult re = kResultFalse;
        if (controller) {
            s.seek(0, IBStream::kIBSeekSet, nullptr);
            controller->setComponentState(&s);
            // Crucial for split-architecture synths like Native Instruments Massive X:
            // IEditController owns the preset/routing compiler and pushes the compiled DSP graph
            // to IComponent via IConnectionPoint + Qt timers ONLY when controller->setState() is called!
            s.seek(0, IBStream::kIBSeekSet, nullptr);
            re = controller->setState(&s);
        }
        if (rc != kResultOk && re != kResultOk) {
            err = "Both IComponent::setState and IEditController::setState returned non-OK";
            return false;
        }
        // Fast warmup for synchronous synths (Serum, Diva, Surge XT, Vital ~6ms); longer pump for Massive X Qt timers
        std::vector<RawMidiEv> noEv;
        std::vector<float> dummyL, dummyR;
        std::string dummyErr;
        const int passes = isMassiveX ? 16 : 2;
        const double pumpSec = isMassiveX ? 0.04 : 0.003;
        for (int pass = 0; pass < passes; ++pass) {
            pumpMainRunLoop(pumpSec);
            if (handler.restartFlags != 0) {
                handler.restartFlags = 0;
                prepare(sampleRate, dummyErr);
            }
            renderInternal(sampleRate, 120.0, 256, noEv, dummyL, dummyR, dummyErr, false);
        }
        return true;
    }

    bool render(double sr, double bpm, uint32_t totalFrames, const std::vector<RawMidiEv>& midi,
                std::vector<float>& outL, std::vector<float>& outR, std::string& err) {
        return renderInternal(sr, bpm, totalFrames, midi, outL, outR, err, true);
    }

    bool renderInternal(double sr, double bpm, uint32_t totalFrames, const std::vector<RawMidiEv>& midi,
                        std::vector<float>& outL, std::vector<float>& outR, std::string& err,
                        bool flushVoicesFirst) {
        if (std::abs(sr - sampleRate) > 1.0) {
            if (!prepare(sr, err)) return false;
        }
        const int32 outBusCh = std::max<int32>(2, numOutCh);
        const int32 inBusCh = std::max<int32>(2, numInCh);
        std::vector<std::vector<float>> inChBufs(inBusCh, std::vector<float>(maxBlock, 0.0f));
        std::vector<std::vector<float>> outChBufs(outBusCh, std::vector<float>(maxBlock, 0.0f));
        std::vector<float*> inPtrs(inBusCh);
        std::vector<float*> outPtrs(outBusCh);
        for (int32 c = 0; c < inBusCh; ++c) inPtrs[c] = inChBufs[c].data();
        for (int32 c = 0; c < outBusCh; ++c) outPtrs[c] = outChBufs[c].data();

        ParameterChanges inParams;
        EmptyParamChanges outParams;
        EventList evList(256);

        if (!handler.pending.empty()) {
            for (const auto& pe : handler.pending) {
                int32 qIdx = 0;
                if (auto* q = inParams.addParameterData(pe.id, qIdx)) {
                    int32 ptIdx = 0;
                    q->addPoint(0, pe.val, ptIdx);
                }
            }
            handler.pending.clear();
        }

        if (flushVoicesFirst) {
            // Send Note-Off across active probe notes + brief tail drain without destroying async DSP graphs (Massive X!)
            const uint8_t probeNotes[] = {36, 39, 41, 43, 44, 46, 48, 50, 51, 54, 55, 56, 58, 59, 60, 62, 63, 67, 68, 71, 72, 74, 75, 79};
            evList.clear();
            for (uint8_t n : probeNotes) {
                Event e{};
                e.busIndex = 0;
                e.sampleOffset = 0;
                e.type = Event::kNoteOffEvent;
                e.noteOff.channel = 0;
                e.noteOff.pitch = static_cast<int16>(n);
                e.noteOff.velocity = 0.0f;
                e.noteOff.noteId = -1;
                evList.addEvent(e);
            }
            for (int drain = 0; drain < 24; ++drain) {
                ProcessContext ctx{};
                ctx.sampleRate = sampleRate;
                ctx.tempo = 120.0;
                ctx.state = ProcessContext::kPlaying | ProcessContext::kTempoValid;
                AudioBusBuffers inBus{}, outBus{};
                inBus.numChannels = numInCh;
                inBus.channelBuffers32 = inPtrs.data();
                outBus.numChannels = numOutCh;
                outBus.channelBuffers32 = outPtrs.data();
                ProcessData d{};
                d.processMode = kRealtime;
                d.symbolicSampleSize = kSample32;
                d.numSamples = maxBlock;
                d.numInputs = numInCh > 0 ? 1 : 0;
                d.numOutputs = 1;
                d.inputs = numInCh > 0 ? &inBus : nullptr;
                d.outputs = &outBus;
                d.inputParameterChanges = (drain == 0) ? static_cast<IParameterChanges*>(&inParams) : static_cast<IParameterChanges*>(&outParams);
                d.outputParameterChanges = &outParams;
                d.inputEvents = (drain == 0) ? &evList : nullptr;
                d.processContext = &ctx;
                processor->process(d);
                if (drain == 0) inParams.clearQueue();
            }
        }

        outL.assign(totalFrames, 0.0f);
        outR.assign(totalFrames, 0.0f);

        size_t evIdx = 0;
        uint32_t cursor = 0;
        while (cursor < totalFrames) {
            const uint32_t blk = std::min<uint32_t>(static_cast<uint32_t>(maxBlock), totalFrames - cursor);
            evList.clear();

            while (evIdx < midi.size() && midi[evIdx].frame < cursor + blk) {
                const auto& m = midi[evIdx++];
                const int32 offset = static_cast<int32>(m.frame >= cursor ? m.frame - cursor : 0);
                const uint8_t cmd = m.status & 0xF0;
                const int16 ch = static_cast<int16>(m.status & 0x0F);
                if (cmd == 0x90 && m.data2 > 0) {
                    Event e{};
                    e.busIndex = 0;
                    e.sampleOffset = offset;
                    e.type = Event::kNoteOnEvent;
                    e.noteOn.channel = ch;
                    e.noteOn.pitch = static_cast<int16>(m.data1 & 0x7F);
                    e.noteOn.tuning = 0.0f;
                    e.noteOn.velocity = static_cast<float>(m.data2 & 0x7F) / 127.0f;
                    e.noteOn.length = 0;
                    e.noteOn.noteId = -1;
                    evList.addEvent(e);
                } else if (cmd == 0x80 || (cmd == 0x90 && m.data2 == 0)) {
                    Event e{};
                    e.busIndex = 0;
                    e.sampleOffset = offset;
                    e.type = Event::kNoteOffEvent;
                    e.noteOff.channel = ch;
                    e.noteOff.pitch = static_cast<int16>(m.data1 & 0x7F);
                    e.noteOff.velocity = 0.0f;
                    e.noteOff.noteId = -1;
                    e.noteOff.tuning = 0.0f;
                    evList.addEvent(e);
                }
            }

            for (int32 c = 0; c < outBusCh; ++c) {
                std::fill(outChBufs[c].begin(), outChBufs[c].begin() + blk, 0.0f);
            }

            ProcessContext ctx{};
            ctx.sampleRate = sampleRate;
            ctx.projectTimeSamples = static_cast<TSamples>(cursor);
            ctx.tempo = bpm > 1.0 ? bpm : 120.0;
            ctx.projectTimeMusic = (static_cast<double>(cursor) / sampleRate) * (ctx.tempo / 60.0);
            ctx.timeSigNumerator = 4;
            ctx.timeSigDenominator = 4;
            ctx.state = ProcessContext::kPlaying | ProcessContext::kTempoValid |
                        ProcessContext::kTimeSigValid | ProcessContext::kProjectTimeMusicValid;

            AudioBusBuffers inBus{}, outBus{};
            inBus.numChannels = numInCh;
            inBus.channelBuffers32 = inPtrs.data();
            outBus.numChannels = numOutCh;
            outBus.channelBuffers32 = outPtrs.data();

            ProcessData data{};
            data.processMode = kRealtime;
            data.symbolicSampleSize = kSample32;
            data.numSamples = static_cast<int32>(blk);
            data.numInputs = numInCh > 0 ? 1 : 0;
            data.numOutputs = 1;
            data.inputs = numInCh > 0 ? &inBus : nullptr;
            data.outputs = &outBus;
            data.inputParameterChanges = &inParams;
            data.outputParameterChanges = &outParams;
            data.inputEvents = &evList;
            data.processContext = &ctx;

            if (processor->process(data) != kResultOk) {
                err = "IAudioProcessor::process failed";
                return false;
            }
            inParams.clearQueue();

            std::memcpy(outL.data() + cursor, outChBufs[0].data(), blk * sizeof(float));
            if (numOutCh > 1) {
                std::memcpy(outR.data() + cursor, outChBufs[1].data(), blk * sizeof(float));
            } else {
                std::memcpy(outR.data() + cursor, outChBufs[0].data(), blk * sizeof(float));
            }
            cursor += blk;
        }
        return true;
    }
};

static bool readExact(FILE* f, void* dst, size_t n) {
    return std::fread(dst, 1, n, f) == n;
}

static bool writeExact(FILE* f, const void* src, size_t n) {
    return std::fwrite(src, 1, n, f) == n;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage:\n  %s --inspect <Plugin.vst3> [test_state_file]\n  %s --daemon <Plugin.vst3> [sample_rate]\n", argv[0], argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const std::string vst3Path = argv[2];

    FILE* protoOut = stdout;
    if (mode == "--daemon") {
        // Isolate binary protocol pipe on a private dup'd FD and route any plugin printf/std::cout chatter to stderr!
        int dupFd = ::dup(STDOUT_FILENO);
        if (dupFd < 0) return 1;
        ::dup2(STDERR_FILENO, STDOUT_FILENO);
        protoOut = ::fdopen(dupFd, "wb");
        if (!protoOut) return 1;
    }

    initHeadlessCocoa();
    HostedVst3 host;
    std::string err;
    if (!host.open(vst3Path, 48000.0, err)) {
        std::fprintf(stderr, "ERROR opening %s: %s\n", vst3Path.c_str(), err.c_str());
        return 1;
    }

    if (mode == "--inspect") {
        std::printf("Opened VST3: %s (Class: '%s', inCh=%d, outCh=%d)\n",
                    vst3Path.c_str(), host.className.c_str(), host.numInCh, host.numOutCh);
        std::printf("CID: ");
        for (int i = 0; i < 16; ++i) std::printf("%02X", host.classCid[i]);
        std::printf("\n");

        std::vector<uint8_t> st;
        if (host.getComponentState(st)) {
            std::printf("IComponent::getState size = %zu bytes\n", st.size());
            std::vector<RawMidiEv> initEvs = {{0, 0x90, 60, 100, 0}, {16000, 0x80, 60, 0, 0}};
            std::vector<float> il, ir;
            std::string iErr;
            if (host.render(48000.0, 120.0, 24000, initEvs, il, ir, iErr)) {
                double sq = 0.0;
                for (size_t i = 0; i < il.size(); ++i) sq += 0.5 * (il[i] * il[i] + ir[i] * ir[i]);
                std::printf("Default Init C4 render RMS = %.5f\n", std::sqrt(sq / il.size()));
            }
            const size_t show = std::min<size_t>(st.size(), 96);
            std::printf("Hex[0..%zu]: ", show);
            for (size_t i = 0; i < show; ++i) std::printf("%02x ", st[i]);
            std::printf("\nASCII[0..%zu]: ", show);
            for (size_t i = 0; i < show; ++i) {
                const uint8_t c = st[i];
                std::printf("%c", (c >= 32 && c < 127) ? char(c) : '.');
            }
        std::printf("\n");
        if (st.size() > 160) {
            const size_t show2 = std::min<size_t>(st.size() - 160, 64);
            std::printf("ASCII[160..%zu]: ", 160 + show2);
            for (size_t i = 0; i < show2; ++i) {
                const uint8_t c = st[160 + i];
                std::printf("%c", (c >= 32 && c < 127) ? char(c) : '.');
            }
            std::printf("\n");
        }
        } else {
            std::printf("IComponent::getState failed\n");
        }

        if (argc >= 4) {
            std::ifstream ifs(argv[3], std::ios::binary);
            std::vector<uint8_t> testBytes((std::istreambuf_iterator<char>(ifs)),
                                           std::istreambuf_iterator<char>());
            std::string setErr;
            bool ok = host.setComponentState(testBytes.data(), testBytes.size(), setErr);
            std::printf("setState(%s, %zu bytes) -> %s (%s)\n",
                        argv[3], testBytes.size(), ok ? "OK" : "FAIL", setErr.c_str());
            if (ok) {
                std::vector<RawMidiEv> evs = {
                    {0, 0x90, 60, 100, 0},
                    {16000, 0x80, 60, 0, 0},
                };
                std::vector<float> l, r;
                if (host.render(48000.0, 120.0, 24000, evs, l, r, setErr)) {
                    double sumSq = 0.0;
                    for (size_t i = 0; i < l.size(); ++i) sumSq += 0.5 * (l[i] * l[i] + r[i] * r[i]);
                    std::printf("Test C4 render RMS = %.5f\n", std::sqrt(sumSq / l.size()));
                }
            }
        }
        std::fflush(stdout);
        std::_Exit(0);
    }

    if (mode == "--daemon") {
        FILE* inF = stdin;
        FILE* outF = protoOut;

        while (true) {
            uint8_t op = 0;
            if (!readExact(inF, &op, 1)) break;
            if (op == 9) break;

            if (op == 1) {
                uint32_t len = 0;
                if (!readExact(inF, &len, 4)) break;
                std::vector<uint8_t> buf(len);
                if (len > 0 && !readExact(inF, buf.data(), len)) break;
                std::string sErr;
                bool ok = host.setComponentState(buf.data(), buf.size(), sErr);
                uint8_t status = ok ? 1 : 0;
                uint32_t msgLen = ok ? 0 : static_cast<uint32_t>(sErr.size());
                writeExact(outF, &status, 1);
                writeExact(outF, &msgLen, 4);
                if (msgLen > 0) writeExact(outF, sErr.data(), msgLen);
                std::fflush(outF);
            } else if (op == 2) {
                float sr = 48000.0f;
                float bpm = 120.0f;
                uint32_t totalFrames = 0;
                uint32_t numEvents = 0;
                if (!readExact(inF, &sr, 4) || !readExact(inF, &bpm, 4) ||
                    !readExact(inF, &totalFrames, 4) || !readExact(inF, &numEvents, 4)) {
                    break;
                }
                std::vector<RawMidiEv> evs(numEvents);
                if (numEvents > 0 && !readExact(inF, evs.data(), numEvents * sizeof(RawMidiEv))) {
                    break;
                }
                std::sort(evs.begin(), evs.end(),
                          [](const RawMidiEv& a, const RawMidiEv& b) { return a.frame < b.frame; });
                std::vector<float> l, r;
                std::string rErr;
                bool ok = host.render(sr, bpm, totalFrames, evs, l, r, rErr);
                if (ok) {
                    uint8_t status = 1;
                    uint32_t framesOut = static_cast<uint32_t>(l.size());
                    writeExact(outF, &status, 1);
                    writeExact(outF, &framesOut, 4);
                    writeExact(outF, l.data(), framesOut * sizeof(float));
                    writeExact(outF, r.data(), framesOut * sizeof(float));
                } else {
                    uint8_t status = 0;
                    uint32_t msgLen = static_cast<uint32_t>(rErr.size());
                    writeExact(outF, &status, 1);
                    writeExact(outF, &msgLen, 4);
                    if (msgLen > 0) writeExact(outF, rErr.data(), msgLen);
                }
                std::fflush(outF);
            } else {
                break;
            }
        }
        // Use _Exit(0) in worker child so buggy vendor C++ static destructors never hang batch crawls on shutdown
        std::_Exit(0);
    }

    return 2;
}
