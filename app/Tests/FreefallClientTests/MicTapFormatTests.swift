import AVFoundation
import Testing
@testable import FreefallClient

/// Public #1207: a 48 kHz USB mic with a 44.1 kHz output device. The tap was
/// installed with the node's output format (44.1 kHz), the hardware ran at
/// 48 kHz, and installTap raised "format mismatch". Synthetic formats only:
/// no audio device, tap or permission prompt.
@Suite struct MicTapFormatTests {
    func format(_ rate: Double, _ channels: AVAudioChannelCount) throws -> AVAudioFormat {
        try #require(AVAudioFormat(standardFormatWithSampleRate: rate, channels: channels))
    }

    @Test func theTapUsesTheInputHardwareFormat() throws {
        let hardware = try format(48_000, 1)
        let node = try format(44_100, 1)  // the output device's rate
        let tap = MicStreamer.tapFormat(hardware: hardware, node: node)
        #expect(tap.sampleRate == 48_000)
        #expect(tap == hardware)
    }

    @Test func theNodeFormatIsTheFallbackWhenTheHardwareReportsNone() throws {
        let node = try format(44_100, 1)
        #expect(MicStreamer.tapFormat(hardware: AVAudioFormat(), node: node) == node)
    }

    /// The chosen format feeds the converter: 48 kHz hardware PCM still
    /// comes out as 24 kHz mono PCM16.
    @Test(arguments: [44_100.0, 48_000.0, 96_000.0])
    func theConverterTakesTheHardwareRate(_ rate: Double) throws {
        let hardware = try format(rate, 1)
        let tap = MicStreamer.tapFormat(hardware: hardware, node: try format(44_100, 1))
        let input = try #require(AVAudioPCMBuffer(pcmFormat: tap, frameCapacity: AVAudioFrameCount(rate / 10)))
        input.frameLength = input.frameCapacity
        let data = try #require(input.floatChannelData)
        for i in 0..<Int(input.frameLength) { data[0][i] = 0.25 * sin(2 * .pi * 440 * Float(i) / Float(rate)) }
        let samples = try #require(PCMConverter(from: tap)).convert(input)
        #expect(samples.count >= 960)  // at least one 40 ms packet at 24 kHz
        #expect(AudioLevel.rms(samples) > 0.1)
    }
}

/// A Bluetooth headset's microphone switches the headset to its 16 kHz call
/// profile once opened. Buffers after the switch arrive in the new format:
/// they must still become audio, not silence.
@Suite struct MicFormatSwitchTests {
    func tone(_ rate: Double, seconds: Double = 0.2) throws -> AVAudioPCMBuffer {
        let fmt = try #require(AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1))
        let buf = try #require(AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(rate * seconds)))
        buf.frameLength = buf.frameCapacity
        let data = try #require(buf.floatChannelData)
        for i in 0..<Int(buf.frameLength) { data[0][i] = 0.25 * sin(2 * .pi * 440 * Float(i) / Float(rate)) }
        return buf
    }

    @Test func buffersAfterAFormatSwitchStillBecomeAudio() throws {
        let mic = MicStreamer()
        var chunks: [Data] = []
        mic.onChunk = { chunks.append($0) }
        mic.handle(try tone(48_000))  // before the headset switched
        let before = chunks.count
        #expect(before > 0)
        let converter = mic.converter
        mic.handle(try tone(16_000))  // the call profile
        #expect(mic.converter !== converter, "a buffer in a new format gets a new converter")
        #expect(mic.converter?.inputFormat.sampleRate == 16_000)
        let after = chunks.dropFirst(before)
        #expect(after.count >= 4, "0.2 s at 16 kHz is about five 40 ms chunks")
        let samples = after.flatMap { d in d.withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) } }
        #expect(AudioLevel.rms(samples) > 0.1, "not silence")
    }

    @Test func theSameFormatKeepsItsConverter() throws {
        let mic = MicStreamer()
        mic.handle(try tone(48_000))
        let converter = mic.converter
        mic.handle(try tone(48_000))
        #expect(mic.converter === converter)
    }

    @Test func aConfigurationChangeWhileStoppedDoesNothing() {
        let mic = MicStreamer()
        mic.restartAfterConfigurationChange()
        #expect(!mic.running)
    }
}
