/**
 * Import converted CellViT++ nuclear centroids into the current image.
 *
 * Use this only when you want centroid markers. Do not import this file
 * together with the polygon file unless you intentionally want duplicates.
 *
 * Script arguments:
 *   args[0]  path to cellvit_nuclei_centroids.geojson
 */

import qupath.lib.io.PathIO

if (args.length < 1) {
    println "Usage: import_cellvit_centroids.groovy <centroids.geojson>"
    return
}

def centroidFile = new File(args[0])
if (!centroidFile.exists()) {
    println "Centroid GeoJSON not found: " + centroidFile
    return
}

if (getCurrentImageData() == null) {
    println "Open the SVS slide before running this script."
    return
}

def existing = getDetectionObjects()
if (!existing.isEmpty()) {
    removeObjects(existing, true)
    println "Cleared existing detections before centroid import."
}

def detections = PathIO.readObjects(centroidFile)
addObjects(detections)
setDetectionDisplayMode(DetectionDisplayMode.CENTROIDS)
println "Imported centroid detections: " + detections.size()
println "Press D to toggle detections. Switch back to polygon detections for contours."
