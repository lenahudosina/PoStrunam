import CoreGraphics
import Foundation
import PDFKit
import Vision

struct TabError: Error {}
struct Fret {
    let x: Double
    let string: Int
    let value: Int
}

func asciiTab(_ frets: [Fret], gap: Double) throws -> String {
    let sorted = frets.sorted { $0.x < $1.x }
    let strings = ["e","B","G","D","A","E"]
    var rows = strings.map { $0 + "|" }
    var position = 0
    while position < sorted.count {
        let first = sorted[position]
        var column: [Int: Int] = [:]
        repeat {
            let fret = sorted[position]
            guard column[fret.string] == nil else { throw TabError() }
            column[fret.string] = fret.value
            position += 1
        } while position < sorted.count && sorted[position].x - first.x < gap * 0.24
        let distance = position < sorted.count ? sorted[position].x - first.x : gap
        let width = max(3, Int((distance / (gap * 0.25)).rounded()))
        for string in rows.indices {
            let label = column[string].map(String.init) ?? ""
            rows[string] += label + String(repeating:"-",count:width-label.count)
        }
    }
    return rows.map { $0 + "|" }.joined(separator:"\n")
}

func recognize(_ page: PDFPage) throws -> [String] {
    let bounds = page.bounds(for: .cropBox)
    guard bounds.width > 0, bounds.height > 0, page.rotation % 360 == 0 else { throw TabError() }
    let scale = min(5, 2800 / max(bounds.width, bounds.height))
    let width = Int(ceil(bounds.width * scale))
    let height = Int(ceil(bounds.height * scale))
    let space = CGColorSpaceCreateDeviceGray()
    guard let context = CGContext(data:nil, width:width, height:height, bitsPerComponent:8,
                                  bytesPerRow:width, space:space,
                                  bitmapInfo:CGImageAlphaInfo.none.rawValue),
          let pixels = context.data?.assumingMemoryBound(to:UInt8.self) else { throw TabError() }
    context.setFillColor(gray:1, alpha:1)
    context.fill(CGRect(x:0,y:0,width:width,height:height))
    context.scaleBy(x:scale,y:scale)
    page.draw(with:.cropBox,to:context)

    var lines: [Int] = []
    var lineStart: Int? = nil
    for y in 0..<height {
        let count = (0..<width).reduce(0) { $0 + (pixels[y*width+$1] < 150 ? 1 : 0) }
        if count > width / 3 {
            if lineStart == nil { lineStart = y }
        } else if let start = lineStart {
            if y-start <= 12 { lines.append((start+y-1)/2) }
            lineStart = nil
        }
    }
    var tabs: [String] = []
    let expression = try NSRegularExpression(pattern:"[0-9]+")
    var index = 0
    while index + 5 < lines.count {
        let staff = Array(lines[index...index+5])
        let gap = Double(staff[5]-staff[0])/5
        let deltas = zip(staff.dropFirst(), staff).map { Double($0-$1) }
        guard gap >= 9, gap <= 150, deltas.allSatisfy({ abs($0-gap)<max(2,gap*0.12) }),
              !(index > 0 && abs(Double(staff[0]-lines[index-1])-gap)<gap*0.15),
              !(index + 6 < lines.count && abs(Double(lines[index+6]-staff[5])-gap)<gap*0.15) else {
            index += 1
            continue
        }
        index += 6
        for y in staff {
            for r in max(0,y-6)...min(height-1,y+6) {
                var start = 0
                for x in 0...width {
                    if x == width || pixels[r*width+x] >= 200 {
                        if x-start > max(24, Int(1.7*gap)) {
                            for position in start..<x { pixels[r*width+position] = 255 }
                        }
                        start = x+1
                    }
                }
            }
        }
        let top = max(0, staff[0]-Int(gap*0.55)), bottom = min(height, staff[5]+Int(gap*0.55)+1)
        guard let crop = context.makeImage()?.cropping(to:CGRect(x:0,y:top,width:width,height:bottom-top)) else { continue }
        let request = VNRecognizeTextRequest()
        request.usesLanguageCorrection = false
        request.recognitionLevel = .accurate
        request.recognitionLanguages = ["en-US"]
        try VNImageRequestHandler(cgImage:crop).perform([request])
        var frets: [Fret] = []
        for finding in request.results ?? [] {
            guard let match = finding.topCandidates(1).first else { continue }
            let value = match.string
            let matches = expression.matches(in:value, range:NSRange(value.startIndex...,in:value))
            let numbers = matches.compactMap { Range($0.range,in:value) }
            for range in numbers {
                guard let box = try match.boundingBox(for: range)?.boundingBox else { continue }
                let y = Double(top) + (1-box.midY) * Double(bottom-top)
                let string = Int(((y-Double(staff[0]))/gap).rounded())
                guard staff.indices.contains(string),
                      abs(y-Double(staff[string])) < gap * 0.31 else { continue }
                guard let fret = Int(value[range]), (0...24).contains(fret) else { throw TabError() }
                frets.append(Fret(x:box.midX * Double(width),string:string,value:fret))
            }
        }
        guard !frets.isEmpty else { throw TabError() }
        tabs.append(try asciiTab(frets,gap:gap))
    }
    return tabs
}

do {
    guard CommandLine.arguments.count == 2,
          let pdf = PDFDocument(url:URL(fileURLWithPath:CommandLine.arguments[1])),
          (1...8).contains(pdf.pageCount) else { throw TabError() }
    var tabs: [String] = []
    for index in 0..<pdf.pageCount {
        guard let page = pdf.page(at:index) else { throw TabError() }
        let pageTabs = try recognize(page)
        guard !pageTabs.isEmpty else { throw TabError() }
        tabs += pageTabs
    }
    print(tabs.joined(separator:"\n\n"))
} catch {
    exit(2)
}
