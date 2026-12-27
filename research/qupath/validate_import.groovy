/**
 * Headless validation of original vs converted CellViT++ GeoJSON import.
 *
 * args[0] original segmentation GeoJSON
 * args[1] converted polygon GeoJSON
 */

import qupath.lib.io.PathIO

if (args.length < 2) {
    println "Usage: validate_import.groovy <original.geojson> <converted.geojson>"
    return
}

def original = PathIO.readObjects(new File(args[0]))
println "ORIGINAL_OBJECTS " + original.size()
original.eachWithIndex { obj, i ->
    println "ORIGINAL " + i + " type=" + obj.getClass().getSimpleName() +
        " class=" + obj.getPathClass() +
        " roi=" + obj.getROI()?.getRoiName() +
        " bounds=" + obj.getROI()?.getBoundsX() + "," + obj.getROI()?.getBoundsY() +
        " " + obj.getROI()?.getBoundsWidth() + "x" + obj.getROI()?.getBoundsHeight()
}

def converted = PathIO.readObjects(new File(args[1]))
println "CONVERTED_OBJECTS " + converted.size()
def classCounts = converted.countBy { it.getPathClass()?.toString() ?: "Unclassified" }
classCounts.each { name, count -> println "CONVERTED_CLASS " + name + " " + count }

def sample = converted.take(3)
sample.each { obj ->
    def roi = obj.getROI()
    println "CONVERTED_SAMPLE class=" + obj.getPathClass() +
        " centroid=" + roi.getCentroidX() + "," + roi.getCentroidY() +
        " area=" + roi.getArea()
}

def server = getCurrentServer()
if (server != null) {
    println "MPP " + server.getPixelCalibration().getAveragedPixelSizeMicrons()
    println "DIMS " + server.getWidth() + "x" + server.getHeight()
}
