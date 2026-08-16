import AVFoundation
import AudioToolbox
import MLX
import SwiftUI
import KokoroSwift
import Combine
import MLXUtilsLibrary
import MediaPlayer

/// The view model that manages text-to-speech functionality using the Kokoro TTS engine.
final class KokoroTTSModel: ObservableObject {
  private static let selectedVoiceKey = "selectedVoice"
  private static let voiceRatingsKey = "voiceRatings"
  private static let speechSpeedKey = "speechSpeed"

  let kokoroTTSEngine: KokoroTTS!
  let audioEngine: AVAudioEngine!
  let playerNode: AVAudioPlayerNode!
  let voices: [String: MLXArray]

  @Published var voiceNames: [String] = []
  @Published var inputText: String = ""

  @Published var selectedVoice: String = "" {
    didSet {
      UserDefaults.standard.set(selectedVoice, forKey: Self.selectedVoiceKey)
    }
  }

  @Published var stringToFollowTheAudio: String = ""

  @Published var voiceRatings: [String: Int] = [:] {
    didSet {
      UserDefaults.standard.set(voiceRatings, forKey: Self.voiceRatingsKey)
    }
  }

  /// Default matches the user's preferred Kokoro speed, but the existing UI remains fully adjustable.
  @Published var speechSpeed: Float = 1.05 {
    didSet {
      UserDefaults.standard.set(speechSpeed, forKey: Self.speechSpeedKey)
    }
  }

  // MARK: - Playback State

  @Published var isPlaying: Bool = false
  @Published var hasAudio: Bool = false
  @Published var isGeneratingAudio: Bool = false
  var shouldCancelGeneration: Bool = false
  @Published var currentTime: Double = 0.0
  @Published var totalDuration: Double = 0.0
  var audioSamples: [Float] = []
  var allTokens: [(text: String, start_ts: Double?, end_ts: Double?, whitespace: String)] = []
  @Published var currentTokenIndex: Int = -1
  var audioFormat: AVAudioFormat?
  var timer: Timer?
  var playbackStartTime: Date?
  var playbackStartPosition: Double = 0.0

  func rating(for voice: String) -> Int {
    voiceRatings[voice] ?? 0
  }

  func setRating(_ rating: Int, for voice: String) {
    voiceRatings[voice] = rating
  }

  init() {
    let modelPath = Bundle.main.url(forResource: "kokoro-v1_0", withExtension: "safetensors")!
    kokoroTTSEngine = KokoroTTS(modelPath: modelPath)

    audioEngine = AVAudioEngine()
    playerNode = AVAudioPlayerNode()
    audioEngine.attach(playerNode)

    let voiceFilePath = Bundle.main.url(forResource: "voices", withExtension: "npz")!
    voices = NpyzReader.read(fileFromPath: voiceFilePath) ?? [:]

    voiceNames = voices.keys.map { String($0.split(separator: ".")[0]) }.sorted(by: <)

    if let savedVoice = UserDefaults.standard.string(forKey: Self.selectedVoiceKey),
       voiceNames.contains(savedVoice) {
      selectedVoice = savedVoice
    } else {
      selectedVoice = voiceNames[0]
    }

    if let savedRatings = UserDefaults.standard.dictionary(forKey: Self.voiceRatingsKey) as? [String: Int] {
      voiceRatings = savedRatings
    }

    let savedSpeed = UserDefaults.standard.float(forKey: Self.speechSpeedKey)
    if savedSpeed > 0 {
      speechSpeed = savedSpeed
    }

    warmUpModel()
    setupRemoteCommandCenter()
  }

  /// Warm up MLX in the background so later selected-text invocations start faster.
  private func warmUpModel() {
    DispatchQueue.global(qos: .userInitiated).async { [self] in
      print("Warming up TTS model...")
      let startTime = Date()
      let _ = try? kokoroTTSEngine.generateAudio(
        voice: voices[selectedVoice + ".npy"]!,
        language: selectedVoice.first == "a" ? .enUS : .enGB,
        text: "Hello",
        speed: 1.0
      )
      let elapsed = Date().timeIntervalSince(startTime)
      print("Model warm-up complete in \(String(format: "%.2f", elapsed))s")
    }
  }

  /// Cheap streaming-safe level adjustment. Unlike whole-file loudness normalization,
  /// this does not delay playback while waiting for all text to finish generating.
  private func levelChunk(_ samples: [Float]) -> [Float] {
    guard !samples.isEmpty else { return samples }
    var peak: Float = 0
    for sample in samples {
      peak = max(peak, abs(sample))
    }
    guard peak > 0.0001 else { return samples }

    // Keep headroom and cap gain so quiet breaths/noise never get exaggerated heavily.
    let targetPeak: Float = 0.82
    let gain = min(targetPeak / peak, 1.40)
    guard gain > 1.02 else { return samples }
    return samples.map { max(-0.98, min(0.98, $0 * gain)) }
  }

  private func silence(seconds: Double, sampleRate: Double) -> [Float] {
    Array(repeating: 0, count: max(0, Int(sampleRate * seconds)))
  }

  /// Converts text to speech and begins playback as soon as the first short chunk is ready.
  /// Later chunks continue generating in the background for low-latency selected-text reading.
  func say(_ text: String) {
    stop()

    isGeneratingAudio = true
    shouldCancelGeneration = false

    // Local preprocessing only: pronunciation cleanup and paragraph preservation are very cheap.
    let processedText = preprocessForSpeech(text)
    let chunks = splitIntoSpeechChunks(processedText)
    guard !chunks.isEmpty else {
      isGeneratingAudio = false
      return
    }
    print("Split text into \(chunks.count) speech chunk(s)")

    let sampleRate = Double(KokoroTTS.Constants.samplingRate)
    let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1)!
    audioFormat = format

    audioEngine.connect(playerNode, to: audioEngine.mainMixerNode, format: format)

    let outputUnit = audioEngine.outputNode.audioUnit!
    var bufferSize: UInt32 = 2048
    AudioUnitSetProperty(
      outputUnit,
      kAudioDevicePropertyBufferFrameSize,
      kAudioUnitScope_Global,
      0,
      &bufferSize,
      UInt32(MemoryLayout<UInt32>.size)
    )

    do {
      try audioEngine.start()
    } catch {
      print("Audio engine failed to start: \(error.localizedDescription)")
      isGeneratingAudio = false
      return
    }

    audioSamples = []
    allTokens = []
    hasAudio = true
    currentTime = 0.0
    totalDuration = 0.0
    stringToFollowTheAudio = ""

    let voice = voices[selectedVoice + ".npy"]!
    let language: Language = selectedVoice.first == "a" ? .enUS : .enGB
    let speed = speechSpeed

    DispatchQueue.global(qos: .userInitiated).async { [weak self] in
      guard let self else { return }

      var totalAudioLength: Double = 0.0

      for (index, chunkInfo) in chunks.enumerated() {
        if self.shouldCancelGeneration {
          print("Generation cancelled")
          break
        }

        let chunk = chunkInfo.text
        print("Processing chunk \(index + 1)/\(chunks.count): \"\(chunk.prefix(50))...\"")

        // Give each fresh inference a tiny punctuation lead-in to reduce weak/swallowed openings.
        let synthesisText = ". " + chunk

        let generated: ([Float], [MToken]?)
        do {
          generated = try self.kokoroTTSEngine.generateAudio(
            voice: voice,
            language: language,
            text: synthesisText,
            speed: speed
          )
        } catch KokoroTTS.KokoroTTSError.tooManyTokens {
          print("Chunk \(index + 1) exceeded token limit; re-splitting...")
          let subChunks = self.splitLongSentence(chunk)
          var combinedAudio: [Float] = []
          var combinedTokens: [MToken] = []
          var subFailed = false

          for (subIndex, subChunk) in subChunks.enumerated() {
            guard !self.shouldCancelGeneration else { break }
            do {
              let (subAudio, subTokens) = try self.kokoroTTSEngine.generateAudio(
                voice: voice,
                language: language,
                text: ". " + subChunk,
                speed: speed
              )
              if !combinedAudio.isEmpty {
                combinedAudio.append(contentsOf: self.silence(seconds: 0.055, sampleRate: sampleRate))
              }
              combinedAudio.append(contentsOf: subAudio)
              if let subTokens {
                combinedTokens.append(contentsOf: subTokens)
              }
            } catch {
              print("Failed sub-chunk \(subIndex + 1)/\(subChunks.count): \(error)")
              subFailed = true
            }
          }

          if combinedAudio.isEmpty && subFailed {
            continue
          }
          generated = (combinedAudio, combinedTokens.isEmpty ? nil : combinedTokens)
        } catch {
          print("Failed to generate chunk \(index + 1): \(error)")
          continue
        }

        var audio = self.levelChunk(generated.0)
        let speechAudioLength = Double(audio.count) / sampleRate
        let currentTotalLength = totalAudioLength

        // Match the user's preferred cadence without blocking generation/playback.
        if index < chunks.count - 1 {
          let pause = chunkInfo.paragraphEnd ? 0.34 : 0.10
          audio.append(contentsOf: self.silence(seconds: pause, sampleRate: sampleRate))
        }
        let scheduledAudioLength = Double(audio.count) / sampleRate

        DispatchQueue.main.async {
          self.audioSamples.append(contentsOf: audio)

          if let tokenArray = generated.1 {
            if index > 0 && !self.allTokens.isEmpty {
              self.allTokens.append((
                text: " ",
                start_ts: currentTotalLength,
                end_ts: currentTotalLength,
                whitespace: ""
              ))
            }
            for token in tokenArray {
              let adjustedStart = token.start_ts.map { $0 + currentTotalLength }
              let adjustedEnd = token.end_ts.map { $0 + currentTotalLength }
              self.allTokens.append((
                text: token.text,
                start_ts: adjustedStart,
                end_ts: adjustedEnd,
                whitespace: token.whitespace
              ))
            }
          }

          guard let buffer = self.createBuffer(from: audio, format: format) else { return }
          let options: AVAudioPlayerNodeBufferOptions = index == 0 ? .interrupts : []
          self.playerNode.scheduleBuffer(buffer, at: nil, options: options, completionHandler: nil)

          if index == 0 {
            self.playerNode.play()
            self.isPlaying = true
            self.playbackStartTime = Date()
            self.playbackStartPosition = 0.0
            self.startPlaybackTimer()
          }

          self.totalDuration = currentTotalLength + scheduledAudioLength
          self.updateNowPlayingInfo()
        }

        totalAudioLength += scheduledAudioLength
        print(
          "Chunk \(index + 1) speech length: "
            + String(format: "%.4f", speechAudioLength)
            + ", scheduled: "
            + String(format: "%.4f", scheduledAudioLength)
        )
      }

      print("Total audio length: " + String(format: "%.4f", totalAudioLength))
      DispatchQueue.main.async {
        self.isGeneratingAudio = false
      }
    }
  }
}
