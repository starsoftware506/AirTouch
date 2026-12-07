import SwiftUI
import Combine
import AVFoundation
import Vision
import ApplicationServices

// MARK: - App

@main
struct AirTouchApp: App {
    @StateObject private var controller = MouseController()

    var body: some Scene {
        MenuBarExtra("AirTouch", systemImage: "hand.point.up.left") {
            VStack(spacing: 10) {
                Text(controller.status)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)

                if controller.isRunning {
                    Text(String(format: "Pinch ratio: %.2f", controller.ratio))
                        .font(.footnote)
                        .monospacedDigit()

                    HStack(spacing: 12) {
                        Label(controller.locked ? "Locked" : "Free",
                              systemImage: controller.locked ? "lock.fill" : "lock.open")
                        Label(controller.clicked ? "Clicked" : "Ready",
                              systemImage: "cursorarrow.click")
                        Label(controller.scrolling ? "Scrolling" : "Move",
                              systemImage: controller.scrolling ? "arrow.up.arrow.down" : "hand.draw")
                    }
                    .font(.footnote)
                }

                Divider()

                Button(controller.isRunning ? "Stop" : "Start") {
                    controller.isRunning ? controller.stop() : controller.start()
                }
                .keyboardShortcut(.defaultAction)

                Button("Quit AirTouch") {
                    controller.stop()
                    NSApplication.shared.terminate(nil)
                }
            }
            .padding(8)
            .frame(width: 260)
        }
    }
}

// MARK: - Controller (UI state)

final class MouseController: ObservableObject {
    @Published var isRunning = false
    @Published var status = "Stopped"
    @Published var ratio = 0.0
    @Published var locked = false
    @Published var clicked = false
    @Published var scrolling = false

    private let engine = HandMouseEngine()

    init() {
        engine.onUpdate = { [weak self] ratio, locked, clicked, scrolling in
            DispatchQueue.main.async {
                self?.ratio = ratio
                self?.locked = locked
                self?.clicked = clicked
                self?.scrolling = scrolling
            }
        }
        engine.onStatus = { [weak self] text in
            DispatchQueue.main.async { self?.status = text }
        }
    }

    func start() {
        let options = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
        guard AXIsProcessTrustedWithOptions(options) else {
            status = "Allow AirTouch in Privacy & Security, then press Start again."
            return
        }

        AVCaptureDevice.requestAccess(for: .video) { granted in
            DispatchQueue.main.async {
                guard granted else {
                    self.status = "Camera access denied."
                    return
                }
                self.engine.start()
                self.isRunning = true
                self.status = "Running - show your hand"
            }
        }
    }

    func stop() {
        engine.stop()
        isRunning = false
        status = "Stopped"
        locked = false
        clicked = false
        scrolling = false
    }
}

// MARK: - One Euro filter

struct OneEuro {
    var minCutoff: Double
    var beta: Double
    var dCutoff = 1.0
    private var xPrev: Double?
    private var dxPrev = 0.0
    private var tPrev = 0.0

    init(minCutoff: Double, beta: Double) {
        self.minCutoff = minCutoff
        self.beta = beta
    }

    private func alpha(_ cutoff: Double, _ dt: Double) -> Double {
        let tau = 1.0 / (2 * Double.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)
    }

    mutating func filter(_ x: Double, t: Double) -> Double {
        guard let prev = xPrev else {
            xPrev = x
            tPrev = t
            return x
        }
        let dt = max(t - tPrev, 1e-3)
        let dx = (x - prev) / dt
        let aD = alpha(dCutoff, dt)
        let dxHat = aD * dx + (1 - aD) * dxPrev
        let cutoff = minCutoff + beta * abs(dxHat)
        let a = alpha(cutoff, dt)
        let xHat = a * x + (1 - a) * prev
        xPrev = xHat
        dxPrev = dxHat
        tPrev = t
        return xHat
    }

    mutating func reset() { xPrev = nil }
}

// MARK: - Tracking engine

final class HandMouseEngine: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {

    // Mapping mode
    let absoluteMapping = true
    let matchAspect = true
    let insetX = 0.25
    let insetY = 0.25

    // Gesture thresholds: ratio of thumb-finger distance to palm size
    let pinchOnRatio = 0.20
    let freezeEnterRatio = 0.40
    let freezeExitRatio = 0.60

    // Scroll thresholds
    let scrollOnRatio = 0.35
    let scrollOffRatio = 0.55
    let scrollGain = 4.0

    // Finger detection
    let allowEitherFinger = true

    // Relative mode only
    let baseGain = 0.7
    let accel = 1.5
    let maxGain = 4.0

    let pinchConfirm = 0.04
    let freezeLookback = 0.15
    let clickPress = 0.03

    var onUpdate: ((Double, Bool, Bool, Bool) -> Void)?
    var onStatus: ((String) -> Void)?

    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "airtouch.video", qos: .userInteractive)
    private let handPose = VNDetectHumanHandPoseRequest()

    private var filterX = OneEuro(minCutoff: 1.0, beta: 12)
    private var filterY = OneEuro(minCutoff: 1.0, beta: 12)

    private var frozen = false
    private var freezeX = 0.0
    private var freezeY = 0.0
    private var history: [(t: Double, x: Double, y: Double)] = []
    private var clicked = false
    private var pinchStart: Double?
    private var lastUI = 0.0

    private var scrolling = false
    private var scrollRefX = 0.0
    private var scrollRefY = 0.0
    private var scrollAccumX = 0.0
    private var scrollAccumY = 0.0

    private var hasRef = false
    private var lastX = 0.0
    private var lastY = 0.0
    private var lastT = 0.0

    private let screen = CGDisplayBounds(CGMainDisplayID())
    private var cursorX = 0.0
    private var cursorY = 0.0
    private var configured = false

    private var mapX0 = 0.0
    private var mapX1 = 1.0
    private var mapY0 = 0.0
    private var mapY1 = 1.0

    override init() {
        super.init()
        handPose.maximumHandCount = 1
        cursorX = screen.width / 2
        cursorY = screen.height / 2

        let cameraAspect = 640.0 / 480.0
        let screenAspect = screen.width / screen.height
        var visibleW = 1.0
        var visibleH = 1.0
        if matchAspect {
            if screenAspect > cameraAspect {
                visibleH = cameraAspect / screenAspect
            } else {
                visibleW = screenAspect / cameraAspect
            }
        }
        mapX0 = insetX + (1 - visibleW) / 2
        mapX1 = 1 - insetX - (1 - visibleW) / 2
        mapY0 = insetY + (1 - visibleH) / 2
        mapY1 = 1 - insetY - (1 - visibleH) / 2
    }

    func start() {
        queue.async {
            if !self.configured { self.configure() }
            if !self.session.isRunning { self.session.startRunning() }
        }
    }

    func stop() {
        queue.async {
            if self.session.isRunning { self.session.stopRunning() }
            self.resetState()
            self.onUpdate?(0, false, false, false)
        }
    }

    private func configure() {
        session.beginConfiguration()
        session.sessionPreset = .vga640x480

        guard let device = AVCaptureDevice.default(for: .video),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else {
            onStatus?("No camera found.")
            session.commitConfiguration()
            return
        }
        session.addInput(input)

        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        if session.canAddOutput(output) { session.addOutput(output) }

        session.commitConfiguration()
        configured = true
    }

    private func resetState() {
        frozen = false
        clicked = false
        scrolling = false
        pinchStart = nil
        hasRef = false
        history.removeAll()
        filterX.reset()
        filterY.reset()
        lastUI = 0
    }

    private func report(_ ratio: Double, _ now: Double) {
        if now - lastUI > 0.1 {
            lastUI = now
            onUpdate?(ratio, frozen, clicked, scrolling)
        }
    }

    // MARK: Frame processing

    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {

        let handler = VNImageRequestHandler(cmSampleBuffer: sampleBuffer,
                                            orientation: .up,
                                            options: [:])
        guard (try? handler.perform([handPose])) != nil,
              let hand = handPose.results?.first,
              let wrist = try? hand.recognizedPoint(.wrist),
              let indexMCP = try? hand.recognizedPoint(.indexMCP),
              let middleMCP = try? hand.recognizedPoint(.middleMCP),
              let ringMCP = try? hand.recognizedPoint(.ringMCP),
              let littleMCP = try? hand.recognizedPoint(.littleMCP),
              let indexTip = try? hand.recognizedPoint(.indexTip),
              let middleTip = try? hand.recognizedPoint(.middleTip),
              let ringTip = try? hand.recognizedPoint(.ringTip),
              let littleTip = try? hand.recognizedPoint(.littleTip),
              let thumbTip = try? hand.recognizedPoint(.thumbTip),
              wrist.confidence > 0.3,
              indexMCP.confidence > 0.3,
              middleMCP.confidence > 0.3,
              ringMCP.confidence > 0.3,
              littleMCP.confidence > 0.3,
              indexTip.confidence > 0.3,
              middleTip.confidence > 0.3,
              ringTip.confidence > 0.3,
              littleTip.confidence > 0.3,
              thumbTip.confidence > 0.3 else {
            if hasRef || frozen || clicked || scrolling {
                resetState()
                onUpdate?(0, false, false, false)
            }
            return
        }

        let now = CACurrentMediaTime()

        let palm = hypot(wrist.location.x - middleMCP.location.x,
                         wrist.location.y - middleMCP.location.y)
        guard palm > 0.02 else { return }

        var dist = hypot(indexTip.location.x - thumbTip.location.x,
                         indexTip.location.y - thumbTip.location.y)
        if allowEitherFinger && middleTip.confidence > 0.3 {
            let distMiddle = hypot(middleTip.location.x - thumbTip.location.x,
                                   middleTip.location.y - thumbTip.location.y)
            dist = min(dist, distMiddle)
        }
        let ratio = dist / palm

        let scrollDist = (hypot(indexTip.location.x - thumbTip.location.x, indexTip.location.y - thumbTip.location.y)
                          + hypot(middleTip.location.x - thumbTip.location.x, middleTip.location.y - thumbTip.location.y)
                          + hypot(ringTip.location.x - thumbTip.location.x, ringTip.location.y - thumbTip.location.y)
                          + hypot(littleTip.location.x - thumbTip.location.x, littleTip.location.y - thumbTip.location.y)) / 4
        let scrollRatio = scrollDist / palm

        let centerX = (indexMCP.location.x + middleMCP.location.x +
                       ringMCP.location.x + littleMCP.location.x) / 4
        let centerY = (indexMCP.location.y + middleMCP.location.y +
                       ringMCP.location.y + littleMCP.location.y) / 4

        // Raw (unfiltered) hand position for instant scroll response
        let rawX = 1 - centerX
        let rawY = 1 - centerY

        // Filtered position for cursor movement
        let fx = filterX.filter(rawX, t: now)
        let fy = filterY.filter(rawY, t: now)

        if !scrolling {
            if scrollRatio < scrollOnRatio {
                scrolling = true
                frozen = true
                freezeX = cursorX
                freezeY = cursorY
                scrollRefX = rawX
                scrollRefY = rawY
                scrollAccumX = 0
                scrollAccumY = 0
                pinchStart = nil
                lastUI = 0
            }
        } else if scrollRatio >= scrollOffRatio {
            scrolling = false
            frozen = false
            history.removeAll()
            lastUI = 0
        }

        if scrolling {
            // Use raw deltas for zero-lag scrolling
            let dx = rawX - scrollRefX
            let dy = rawY - scrollRefY
            scrollRefX = rawX
            scrollRefY = rawY

            scrollAccumX += dx * scrollGain * screen.width
            scrollAccumY += dy * scrollGain * screen.height

            let pixelsX = Int32(scrollAccumX)
            let pixelsY = Int32(scrollAccumY)
            if pixelsX != 0 {
                scrollHorizontal(pixelsX)
                scrollAccumX -= Double(pixelsX)
            }
            if pixelsY != 0 {
                scrollVertical(pixelsY)
                scrollAccumY -= Double(pixelsY)
            }

            if frozen {
                cursorX = freezeX
                cursorY = freezeY
                post(.mouseMoved, cursorX, cursorY)
            }

            report(ratio, now)
            return
        }

        if absoluteMapping {
            let nx = min(max((fx - mapX0) / (mapX1 - mapX0), 0), 1)
            let ny = min(max((fy - mapY0) / (mapY1 - mapY0), 0), 1)

            if !frozen {
                cursorX = nx * (screen.width - 1)
                cursorY = ny * (screen.height - 1)
                history.append((now, cursorX, cursorY))
            }
        } else {
            if !hasRef {
                if let loc = CGEvent(source: nil)?.location {
                    cursorX = loc.x
                    cursorY = loc.y
                }
                lastX = fx
                lastY = fy
                lastT = now
                hasRef = true
            }

            let dt = max(now - lastT, 1e-3)
            let dnx = fx - lastX
            let dny = fy - lastY
            lastX = fx
            lastY = fy
            lastT = now

            let speed = hypot(dnx, dny) / dt
            let gain = min(baseGain + accel * speed, maxGain)

            if !frozen {
                cursorX = min(max(cursorX + dnx * gain * screen.width, 0), screen.width - 1)
                cursorY = min(max(cursorY + dny * gain * screen.height, 0), screen.height - 1)
                history.append((now, cursorX, cursorY))
            }
        }
        history.removeAll { now - $0.t > freezeLookback }

        if ratio < freezeEnterRatio && !frozen {
            frozen = true
            if let first = history.first {
                freezeX = first.x
                freezeY = first.y
            } else {
                freezeX = cursorX
                freezeY = cursorY
            }
        } else if ratio >= freezeExitRatio && frozen {
            frozen = false
            history.removeAll()
        }

        if frozen {
            cursorX = freezeX
            cursorY = freezeY
        }

        post(.mouseMoved, cursorX, cursorY)

        if !clicked {
            if ratio < pinchOnRatio {
                if let start = pinchStart {
                    if now - start >= pinchConfirm {
                        click(cursorX, cursorY)
                        clicked = true
                        lastUI = 0
                    }
                } else {
                    pinchStart = now
                }
            } else {
                pinchStart = nil
            }
        } else if ratio >= freezeExitRatio {
            clicked = false
            pinchStart = nil
        }

        report(ratio, now)
    }

    // MARK: Mouse events

    private func post(_ type: CGEventType, _ x: Double, _ y: Double) {
        CGEvent(mouseEventSource: nil,
                mouseType: type,
                mouseCursorPosition: CGPoint(x: x, y: y),
                mouseButton: .left)?
            .post(tap: .cghidEventTap)
    }

    private func click(_ x: Double, _ y: Double) {
        post(.leftMouseDown, x, y)
        DispatchQueue.global().asyncAfter(deadline: .now() + clickPress) {
            self.post(.leftMouseUp, x, y)
        }
    }

    private func scrollVertical(_ pixels: Int32) {
        guard let event = CGEvent(scrollWheelEvent2Source: nil,
                                  units: .pixel,
                                  wheelCount: 1,
                                  wheel1: pixels,
                                  wheel2: 0,
                                  wheel3: 0) else { return }
        event.post(tap: .cghidEventTap)
    }

    private func scrollHorizontal(_ pixels: Int32) {
        guard let event = CGEvent(source: nil) else { return }
        event.type = .scrollWheel
        event.setIntegerValueField(.scrollWheelEventDeltaAxis2, value: Int64(pixels))
        event.setIntegerValueField(.scrollWheelEventPointDeltaAxis2, value: Int64(pixels))
        event.post(tap: .cghidEventTap)
    }
}
