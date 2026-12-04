@preconcurrency import CoreML
import CryptoKit
import Foundation
import XCTest

@testable import FluidAudio

/// Records every request that reaches a globally registered URLProtocol and fails it.
private final class RecordingURLProtocol: URLProtocol, @unchecked Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var recorded: [String] = []

    static var requests: [String] {
        lock.lock()
        defer { lock.unlock() }
        return recorded
    }

    static func reset() {
        lock.lock()
        defer { lock.unlock() }
        recorded = []
    }

    override class func canInit(with request: URLRequest) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        recorded.append(request.url?.absoluteString ?? "<nil>")
        return true
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        client?.urlProtocol(self, didFailWithError: URLError(.notConnectedToInternet))
    }

    override func stopLoading() {}
}

final class AsrModelsLoadLocalTests: XCTestCase {

    private var tempDirs: [URL] = []

    override func setUp() {
        super.setUp()
        RecordingURLProtocol.reset()
        URLProtocol.registerClass(RecordingURLProtocol.self)
    }

    override func tearDown() {
        URLProtocol.unregisterClass(RecordingURLProtocol.self)
        for dir in tempDirs {
            try? FileManager.default.removeItem(at: dir)
        }
        tempDirs = []
        super.tearDown()
    }

    // MARK: - Helpers

    private static let allBundles = [
        ModelNames.ASR.preprocessorFile, ModelNames.ASR.encoderFile,
        ModelNames.ASR.decoderFile, ModelNames.ASR.jointV3File,
    ]

    private func makeTempDir(leaf: String = "custom-leaf") throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("AsrModelsLoadLocalTests-\(UUID().uuidString)", isDirectory: true)
        tempDirs.append(root)
        let dir = root.appendingPathComponent(leaf, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func writeGarbageBundle(_ name: String, in dir: URL) throws {
        let bundle = dir.appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: bundle, withIntermediateDirectories: true)
        try Data("not a coreml model".utf8).write(to: bundle.appendingPathComponent("coremldata.bin"))
    }

    private func writeVocabulary(_ data: Data, in dir: URL) throws {
        try data.write(to: dir.appendingPathComponent(ModelNames.ASR.vocabularyFile))
    }

    private func completeVocabularyJSON() throws -> Data {
        var dict: [String: String] = [:]
        for id in 0..<AsrModelVersion.v3.blankId { dict[String(id)] = "t\(id)" }
        return try JSONSerialization.data(withJSONObject: dict)
    }

    /// Sorted entries: relative path, kind, size and SHA-256 of every file and directory.
    private func snapshot(of dir: URL) throws -> [String] {
        let fm = FileManager.default
        let root = dir.resolvingSymlinksInPath().path
        var entries: [String] = ["./|dir"]
        guard let walker = fm.enumerator(at: dir, includingPropertiesForKeys: nil) else { return entries }
        for case let url as URL in walker {
            let rel = String(url.resolvingSymlinksInPath().path.dropFirst(root.count + 1))
            var isDir: ObjCBool = false
            fm.fileExists(atPath: url.path, isDirectory: &isDir)
            if isDir.boolValue {
                entries.append("\(rel)|dir")
            } else {
                let data = try Data(contentsOf: url)
                let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
                entries.append("\(rel)|file|\(data.count)|\(digest)")
            }
        }
        return entries.sorted()
    }

    /// Asserts `loadLocal` throws, leaves `dir` byte-identical and issues no network request.
    private func assertLoadLocalFailsCleanly(
        in dir: URL,
        verify: (Error) -> Void,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        let before = try snapshot(of: dir)
        XCTAssertThrowsError(try AsrModels.loadLocal(from: dir), file: file, line: line) { verify($0) }
        XCTAssertEqual(try snapshot(of: dir), before, "directory was modified", file: file, line: line)
        XCTAssertEqual(RecordingURLProtocol.requests, [], "network requests were made", file: file, line: line)
    }

    // MARK: - Network proof sanity

    func testRecordingProtocolSeesSharedSessionRequests() async {
        let url = URL(string: "https://127.0.0.1:9/probe")!
        _ = try? await URLSession.shared.data(from: url)
        XCTAssertEqual(RecordingURLProtocol.requests, [url.absoluteString])
    }

    // MARK: - Test 1: missing component

    func testLoadLocalThrowsNamingMissingComponent() throws {
        let dir = try makeTempDir()
        for name in Self.allBundles where name != ModelNames.ASR.encoderFile {
            try writeGarbageBundle(name, in: dir)
        }
        try writeVocabulary(try completeVocabularyJSON(), in: dir)

        try assertLoadLocalFailsCleanly(in: dir) { error in
            guard case AsrModelsError.modelNotFound(let name, let url) = error else {
                return XCTFail("expected modelNotFound, got \(error)")
            }
            XCTAssertEqual(name, ModelNames.ASR.encoderFile)
            XCTAssertEqual(
                url.standardizedFileURL.path,
                dir.appendingPathComponent(ModelNames.ASR.encoderFile).standardizedFileURL.path)
            XCTAssertTrue(error.localizedDescription.contains(dir.path))
        }
    }

    // MARK: - Test 2: corrupt bundles (the case where `load` deletes the folder)

    func testLoadLocalThrowsOnCorruptBundles() throws {
        let dir = try makeTempDir()
        for name in Self.allBundles {
            try writeGarbageBundle(name, in: dir)
        }
        try writeVocabulary(try completeVocabularyJSON(), in: dir)

        try assertLoadLocalFailsCleanly(in: dir) { error in
            guard case AsrModelsError.loadingFailed(let reason) = error else {
                return XCTFail("expected loadingFailed, got \(error)")
            }
            XCTAssertTrue(reason.contains(".mlmodelc"), "error must name the failing component: \(reason)")
            XCTAssertTrue(reason.contains(dir.path), "error must carry the full path: \(reason)")
        }
    }

    // MARK: - Test 3: vocabulary missing / invalid

    func testLoadLocalThrowsOnMissingVocabulary() throws {
        let dir = try makeTempDir()
        for name in Self.allBundles {
            try writeGarbageBundle(name, in: dir)
        }

        try assertLoadLocalFailsCleanly(in: dir) { error in
            guard case AsrModelsError.modelNotFound(let name, _) = error else {
                return XCTFail("expected modelNotFound, got \(error)")
            }
            XCTAssertEqual(name, ModelNames.ASR.vocabularyFile)
        }
    }

    func testLoadLocalThrowsOnInvalidVocabularyJSON() throws {
        let dir = try makeTempDir()
        for name in Self.allBundles {
            try writeGarbageBundle(name, in: dir)
        }
        try writeVocabulary(Data("{ not json".utf8), in: dir)

        try assertLoadLocalFailsCleanly(in: dir) { error in
            guard case AsrModelsError.loadingFailed(let reason) = error else {
                return XCTFail("expected loadingFailed, got \(error)")
            }
            XCTAssertTrue(reason.contains(ModelNames.ASR.vocabularyFile), reason)
        }
    }

    func testLoadLocalThrowsOnIncompleteVocabulary() throws {
        let dir = try makeTempDir()
        for name in Self.allBundles {
            try writeGarbageBundle(name, in: dir)
        }
        try writeVocabulary(Data(#"{"0": "a", "1": "b"}"#.utf8), in: dir)

        try assertLoadLocalFailsCleanly(in: dir) { error in
            guard case AsrModelsError.loadingFailed(let reason) = error else {
                return XCTFail("expected loadingFailed, got \(error)")
            }
            XCTAssertTrue(reason.contains(ModelNames.ASR.vocabularyFile), reason)
        }
    }

    // MARK: - Test 4: real model (env-gated)

    func testLoadLocalLoadsRealModelFromArbitraryLeafAndTranscribes() async throws {
        guard let path = ProcessInfo.processInfo.environment["FLUIDAUDIO_TEST_LOCAL_MODEL_DIR"],
            !path.isEmpty
        else {
            throw XCTSkip("FLUIDAUDIO_TEST_LOCAL_MODEL_DIR not set")
        }
        let dir = URL(fileURLWithPath: path, isDirectory: true)
        XCTAssertNotEqual(dir.lastPathComponent, Repo.parakeetV3.folderName)
        let before = try snapshot(of: dir)

        let models = try AsrModels.loadLocal(from: dir)
        XCTAssertNotNil(models.encoder)
        XCTAssertFalse(models.vocabulary.isEmpty)

        let manager = AsrManager(config: .default)
        try await manager.loadModels(models)
        let samples = (0..<(16_000 * 3)).map {
            Float(0.05 * sin(2.0 * Double.pi * 220.0 * Double($0) / 16_000.0))
        }
        var state = TdtDecoderState.make(decoderLayers: await manager.decoderLayerCount)
        _ = try await manager.transcribe(samples, decoderState: &state)

        XCTAssertEqual(try snapshot(of: dir), before, "directory was modified")
        XCTAssertEqual(RecordingURLProtocol.requests, [], "network requests were made")
    }
}
