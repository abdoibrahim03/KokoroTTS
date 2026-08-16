import Foundation

// MARK: - Text Preprocessing

extension KokoroTTSModel {
  struct SpeechChunk {
    let text: String
    let paragraphEnd: Bool
  }

  // KokoroSwift has a 510-token ceiling. Keep the normal chunk size conservative,
  // but use a smaller first chunk so selected-text speech begins quickly.
  private static let maxChunkCharacterLength = 450
  private static let fastStartCharacterLength = 300

  private static let medicalReplacements: [(String, String)] = [
    ("HbA1c", "hemoglobin A one C"),
    ("A1c", "A one C"),
    ("SpO2", "S P O two"),
    ("PaO2", "P A O two"),
    ("PaCO2", "P A C O two"),
    ("FiO2", "F I O two"),
    ("eGFR", "E G F R"),
    ("ECG", "E C G"),
    ("EKG", "E K G"),
    ("EEG", "E E G"),
    ("MRI", "M R I"),
    ("CT", "C T"),
    ("PET", "P E T"),
    ("CBC", "C B C"),
    ("CMP", "C M P"),
    ("BMP", "B M P"),
    ("CRP", "C R P"),
    ("ESR", "E S R"),
    ("TSH", "T S H"),
    ("LDL", "L D L"),
    ("HDL", "H D L"),
    ("INR", "I N R"),
    ("BUN", "B U N"),
    ("COPD", "C O P D"),
    ("ARDS", "A R D S"),
    ("CHF", "C H F"),
    ("CKD", "C K D"),
    ("AKI", "A K I"),
    ("DVT", "D V T"),
    ("TIA", "T I A"),
    ("CVA", "C V A"),
    ("UTI", "U T I"),
    ("ICU", "I C U"),
    ("NICU", "N I C U"),
    ("PICU", "P I C U"),
    ("IV", "I V"),
    ("IM", "I M"),
    ("NPO", "N P O"),
    ("PRN", "P R N"),
    ("BID", "B I D"),
    ("TID", "T I D"),
    ("QID", "Q I D"),
    ("SARS-CoV-2", "SARS CoV two")
  ]

  /// Fast local cleanup modeled on the user's Python Kokoro pipeline.
  /// This does no network or audio work, so it adds negligible latency before synthesis.
  func preprocessForSpeech(_ text: String) -> String {
    var result = text
      .replacingOccurrences(of: "\u{FEFF}", with: "")
      .replacingOccurrences(of: "\r\n", with: "\n")
      .replacingOccurrences(of: "\r", with: "\n")

    // Common HTML entities without pulling in a web/HTML parser.
    let htmlEntities = [
      "&nbsp;": " ", "&amp;": "&", "&lt;": "<", "&gt;": ">",
      "&quot;": "\"", "&#39;": "'", "&apos;": "'"
    ]
    for (entity, decoded) in htmlEntities {
      result = result.replacingOccurrences(of: entity, with: decoded)
    }

    result = replacingRegex(result, pattern: "https?://\\S+|www\\.\\S+", with: " ", options: [.caseInsensitive])
    result = replacingRegex(result, pattern: "\\[(?:\\s*\\d+\\s*[,;–—-]?\\s*)+\\]", with: " ")
    result = replacingRegex(result, pattern: "\\[\\^[^\\]]+\\]", with: " ")
    result = replacingRegex(result, pattern: "```.*?```", with: " ", options: [.dotMatchesLineSeparators])

    var cleanedLines: [String] = []
    for rawLine in result.components(separatedBy: "\n") {
      var line = replacingRegex(rawLine, pattern: "^\\s{0,3}#{1,6}\\s*", with: "")
      line = replacingRegex(line, pattern: "^\\s*(?:[-*•]+|\\d+[.)])\\s+", with: "")
      line = replacingRegex(line, pattern: "[*_`~]+", with: "")
        .trimmingCharacters(in: .whitespacesAndNewlines)

      if !line.isEmpty && line.range(of: "\\w", options: .regularExpression) == nil {
        line = ""
      }

      let wordCount = line.split(whereSeparator: { $0.isWhitespace }).count
      if !line.isEmpty,
         wordCount <= 12,
         let last = line.last,
         !".!?:;".contains(last) {
        line += "."
      }
      cleanedLines.append(line)
    }
    result = cleanedLines.joined(separator: "\n")

    result = result
      .replacingOccurrences(of: "’", with: "'")
      .replacingOccurrences(of: "‘", with: "'")
      .replacingOccurrences(of: "“", with: "\"")
      .replacingOccurrences(of: "”", with: "\"")
      .replacingOccurrences(of: "…", with: "...")

    result = replacingRegex(result, pattern: "(?<=\\d)\\s*[–—-]\\s*(?=\\d)", with: " to ")
    result = replacingRegex(result, pattern: "(\\d+(?:\\.\\d+)?)\\s*%", with: "$1 percent")
    result = replacingRegex(result, pattern: "(\\d+(?:\\.\\d+)?)\\s*°\\s*C\\b", with: "$1 degrees Celsius", options: [.caseInsensitive])
    result = replacingRegex(result, pattern: "(\\d+(?:\\.\\d+)?)\\s*°\\s*F\\b", with: "$1 degrees Fahrenheit", options: [.caseInsensitive])
    result = replacingRegex(result, pattern: "(?<=\\w)\\s*&\\s*(?=\\w)", with: " and ")

    let compoundUnits: [(String, String)] = [
      ("\\bmg\\s*/\\s*dL\\b", "milligrams per deciliter"),
      ("\\bmmol\\s*/\\s*L\\b", "millimoles per liter"),
      ("\\bmEq\\s*/\\s*L\\b", "milliequivalents per liter"),
      ("\\bmcg\\s*/\\s*mL\\b", "micrograms per milliliter"),
      ("\\bmg\\s*/\\s*mL\\b", "milligrams per milliliter"),
      ("\\bunits?\\s*/\\s*(?:mL|ml)\\b", "units per milliliter"),
      ("\\bmm\\s*Hg\\b", "millimeters of mercury")
    ]
    for (pattern, spoken) in compoundUnits {
      result = replacingRegex(result, pattern: pattern, with: spoken, options: [.caseInsensitive])
    }

    for (original, spoken) in Self.medicalReplacements.sorted(by: { $0.0.count > $1.0.count }) {
      result = replaceCompleteTerm(result, original: original, spoken: spoken)
    }

    let numericUnits: [(String, String)] = [
      ("(\\b\\d+(?:\\.\\d+)?)\\s*(?:mcg|µg|μg)\\b", "micrograms"),
      ("(\\b\\d+(?:\\.\\d+)?)\\s*mg\\b", "milligrams"),
      ("(\\b\\d+(?:\\.\\d+)?)\\s*kg\\b", "kilograms"),
      ("(\\b\\d+(?:\\.\\d+)?)\\s*mL\\b", "milliliters"),
      ("(\\b\\d+(?:\\.\\d+)?)\\s*cm\\b", "centimeters"),
      ("(\\b\\d+(?:\\.\\d+)?)\\s*bpm\\b", "beats per minute"),
      ("(\\b\\d+(?:\\.\\d+)?)\\s*IU\\b", "international units")
    ]
    for (pattern, spoken) in numericUnits {
      result = replacingRegex(result, pattern: pattern, with: "$1 \(spoken)", options: [.caseInsensitive])
    }

    // Collapse wrapped lines within a paragraph while preserving blank-line paragraph boundaries.
    var paragraphs: [String] = []
    var currentLines: [String] = []

    func flushParagraph() {
      guard !currentLines.isEmpty else { return }
      var paragraph = currentLines.joined(separator: " ")
      paragraph = replacingRegex(paragraph, pattern: "[ \\t]+", with: " ")
      paragraph = replacingRegex(paragraph, pattern: "\\s+([,.;:!?])", with: "$1")
        .trimmingCharacters(in: .whitespacesAndNewlines)
      if !paragraph.isEmpty {
        paragraphs.append(paragraph)
      }
      currentLines.removeAll(keepingCapacity: true)
    }

    for rawLine in result.components(separatedBy: "\n") {
      let line = replacingRegex(rawLine, pattern: "[ \\t]+", with: " ")
        .trimmingCharacters(in: .whitespacesAndNewlines)
      if line.isEmpty {
        flushParagraph()
      } else {
        currentLines.append(line)
      }
    }
    flushParagraph()

    return paragraphs.joined(separator: "\n\n")
  }

  /// Paragraph-aware chunks. The first chunk is deliberately smaller for low-latency
  /// selected-text reading; later chunks are packed closer to the model-safe limit.
  func splitIntoSpeechChunks(_ text: String) -> [SpeechChunk] {
    let paragraphs = text.components(separatedBy: "\n\n")
      .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
      .filter { !$0.isEmpty }

    var result: [SpeechChunk] = []
    var hasEmittedChunk = false

    for paragraph in paragraphs {
      let sentences = splitSentences(paragraph)
      var pieces: [String] = []

      for sentence in sentences {
        if sentence.count > Self.maxChunkCharacterLength {
          pieces.append(contentsOf: splitLongSentence(sentence, maxLength: Self.maxChunkCharacterLength))
        } else {
          pieces.append(sentence)
        }
      }

      // Only the very first synthesis is capped more tightly. This makes the app begin
      // speaking quickly while all later synthesis uses larger, smoother chunks.
      if !hasEmittedChunk,
         let first = pieces.first,
         first.count > Self.fastStartCharacterLength {
        let firstParts = splitLongSentence(first, maxLength: Self.fastStartCharacterLength)
        pieces.removeFirst()
        pieces.insert(contentsOf: firstParts, at: 0)
      }

      var localChunks: [String] = []
      var current = ""

      for piece in pieces {
        let limit = (!hasEmittedChunk && localChunks.isEmpty && current.isEmpty)
          ? Self.fastStartCharacterLength
          : Self.maxChunkCharacterLength
        let candidate = current.isEmpty ? piece : current + " " + piece

        if !current.isEmpty && candidate.count > limit {
          localChunks.append(finishChunk(current))
          hasEmittedChunk = true
          current = piece
        } else {
          current = candidate
        }
      }

      if !current.isEmpty {
        localChunks.append(finishChunk(current))
        hasEmittedChunk = true
      }

      for (index, chunk) in localChunks.enumerated() {
        result.append(SpeechChunk(text: chunk, paragraphEnd: index == localChunks.count - 1))
      }
    }

    if result.isEmpty {
      let fallback = finishChunk(text.replacingOccurrences(of: "\n", with: " "))
      return fallback.isEmpty ? [] : [SpeechChunk(text: fallback, paragraphEnd: true)]
    }
    return result
  }

  /// Compatibility wrapper for existing callers/tests.
  func splitIntoChunks(_ text: String, sentencesPerChunk: Int = 2) -> [String] {
    splitIntoSpeechChunks(text).map(\.text)
  }

  /// Public fallback used when Kokoro still reports too many tokens.
  func splitLongSentence(_ sentence: String) -> [String] {
    splitLongSentence(sentence, maxLength: Self.maxChunkCharacterLength)
  }

  private func splitLongSentence(_ sentence: String, maxLength: Int) -> [String] {
    let trimmed = sentence.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.count <= maxLength {
      return [trimmed]
    }

    let clauseDelimiters = [
      "(?<=;)\\s+",
      "(?<=,)\\s+",
      "(?<=:)\\s+",
      "\\s+(?=\\b(?:and|but|or|yet|so|which|that|because|although|while|when|where|if)\\b)"
    ]

    for pattern in clauseDelimiters {
      let parts = splitByPattern(trimmed, pattern: pattern)
      if parts.count > 1 {
        let recombined = recombineParts(parts, maxLength: maxLength)
        return recombined.flatMap { part in
          part.count > maxLength ? splitLongSentence(part, maxLength: maxLength) : [part]
        }
      }
    }

    let midpoint = trimmed.index(trimmed.startIndex, offsetBy: trimmed.count / 2)
    if let whitespace = trimmed.rangeOfCharacter(from: .whitespaces, range: midpoint..<trimmed.endIndex)
      ?? trimmed.rangeOfCharacter(from: .whitespaces, options: .backwards, range: trimmed.startIndex..<midpoint) {
      let first = String(trimmed[..<whitespace.lowerBound]).trimmingCharacters(in: .whitespaces)
      let second = String(trimmed[whitespace.upperBound...]).trimmingCharacters(in: .whitespaces)
      var split: [String] = []
      if !first.isEmpty { split.append(contentsOf: splitLongSentence(first, maxLength: maxLength)) }
      if !second.isEmpty { split.append(contentsOf: splitLongSentence(second, maxLength: maxLength)) }
      return split
    }

    return [trimmed]
  }

  // Kept for source compatibility, but the main speech path now uses preprocessForSpeech()
  // rather than rewriting general punctuation into dashes.
  func convertSlashesToDashes(_ text: String) -> String {
    replacingRegex(text, pattern: "(?<=\\p{L})/(?=\\p{L})", with: " - ")
  }

  func removeHyphensFromCompoundWords(_ text: String) -> String {
    replacingRegex(text, pattern: "(?<=\\p{L})-(?=\\p{L})", with: " ")
  }

  func convertParentheticalsToDashes(_ text: String) -> String {
    replacingRegex(text, pattern: "\\(([^)]+)\\)", with: "- $1 -")
  }

  private func splitSentences(_ paragraph: String) -> [String] {
    let pattern = "(?<=[.!?])\\s+(?=[A-Z0-9\\\"'(])"
    guard let regex = try? NSRegularExpression(pattern: pattern) else {
      return [paragraph]
    }

    let range = NSRange(paragraph.startIndex..., in: paragraph)
    var sentences: [String] = []
    var lastEnd = paragraph.startIndex

    regex.enumerateMatches(in: paragraph, range: range) { match, _, _ in
      guard let match, let matchRange = Range(match.range, in: paragraph) else { return }
      let sentence = String(paragraph[lastEnd..<matchRange.lowerBound])
        .trimmingCharacters(in: .whitespacesAndNewlines)
      if !sentence.isEmpty { sentences.append(sentence) }
      lastEnd = matchRange.upperBound
    }

    let remaining = String(paragraph[lastEnd...]).trimmingCharacters(in: .whitespacesAndNewlines)
    if !remaining.isEmpty { sentences.append(remaining) }
    return sentences.isEmpty ? [paragraph] : sentences
  }

  private func finishChunk(_ text: String) -> String {
    var result = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard let last = result.last else { return result }
    if !".!?".contains(last) {
      if ",;:".contains(last) {
        result.removeLast()
        result = result.trimmingCharacters(in: .whitespaces)
      }
      result += "."
    }
    return result
  }

  private func splitByPattern(_ text: String, pattern: String) -> [String] {
    guard let regex = try? NSRegularExpression(pattern: pattern) else { return [text] }
    let range = NSRange(text.startIndex..., in: text)
    var parts: [String] = []
    var lastEnd = text.startIndex

    regex.enumerateMatches(in: text, range: range) { match, _, _ in
      guard let match, let matchRange = Range(match.range, in: text) else { return }
      let part = String(text[lastEnd..<matchRange.lowerBound]).trimmingCharacters(in: .whitespaces)
      if !part.isEmpty { parts.append(part) }
      lastEnd = matchRange.upperBound
    }

    let remaining = String(text[lastEnd...]).trimmingCharacters(in: .whitespaces)
    if !remaining.isEmpty { parts.append(remaining) }
    return parts
  }

  private func recombineParts(_ parts: [String], maxLength: Int) -> [String] {
    var chunks: [String] = []
    var current = ""
    for part in parts {
      let candidate = current.isEmpty ? part : current + " " + part
      if candidate.count > maxLength && !current.isEmpty {
        chunks.append(current)
        current = part
      } else {
        current = candidate
      }
    }
    if !current.isEmpty { chunks.append(current) }
    return chunks
  }

  private func replaceCompleteTerm(_ text: String, original: String, spoken: String) -> String {
    var pattern = NSRegularExpression.escapedPattern(for: original)
    if let first = original.first, first.isLetter || first.isNumber {
      pattern = "(?<!\\w)" + pattern
    }
    if let last = original.last, last.isLetter || last.isNumber {
      pattern += "(?!\\w)"
    }
    return replacingRegex(text, pattern: pattern, with: spoken, options: [.caseInsensitive])
  }

  private func replacingRegex(
    _ text: String,
    pattern: String,
    with replacement: String,
    options: NSRegularExpression.Options = []
  ) -> String {
    guard let regex = try? NSRegularExpression(pattern: pattern, options: options) else {
      return text
    }
    let range = NSRange(text.startIndex..., in: text)
    return regex.stringByReplacingMatches(in: text, range: range, withTemplate: replacement)
  }
}
