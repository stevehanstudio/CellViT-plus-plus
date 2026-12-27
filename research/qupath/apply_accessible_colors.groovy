/**
 * Optionally recolor imported CellViT++ classes with the accessible palette.
 *
 * Script arguments:
 *   args[0]  optional path to a JSON object mapping class names to #RRGGBB
 *
 * Without an argument, the default accessible palette is used.
 * Only display colors change. Detections, classes and coordinates are kept.
 */

import com.google.gson.JsonParser
import qupath.lib.objects.classes.PathClass

def colors = [
    Connective: "#0072B2",
    Inflammatory: "#E69F00",
    Neoplastic: "#CC79A7",
    Epithelial: "#56B4E9",
    Dead: "#555555",
]

if (args.length >= 1 && args[0]) {
    def file = new File(args[0])
    if (!file.exists()) {
        println "Color configuration not found: " + file
        return
    }
    colors = [:]
    JsonParser.parseString(file.text).getAsJsonObject().entrySet().each { entry ->
        colors[entry.getKey()] = entry.getValue().getAsString()
    }
}

colors.each { name, hex ->
    def value = hex.replace("#", "")
    int rgb = Integer.parseInt(value, 16)
    def pathClass = PathClass.fromString(name)
    pathClass.setColor((rgb >> 16) & 0xFF, (rgb >> 8) & 0xFF, rgb & 0xFF)
    println "Set " + name + " to #" + value
}

if (getCurrentImageData() != null) {
    fireHierarchyUpdate()
}
