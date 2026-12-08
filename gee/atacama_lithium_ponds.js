// =====================================================================
// GIST 501B MINI PROJECT – Lithium Evaporation Ponds, Salar de Atacama
// Part 1: Annual Sentinel-2 composites + AlphaEarth embeddings
// Part 2: Training data
// Part 3: Classification, spatial block cross-validation, exports
// Part 4: Reference sample labeling for pond area (Olofsson et al. 2014)
// Years: 2019 (pre-boom), 2022 (price peak), 2024 (post-crash)
//
// AI assistance: portions of this script were drafted with help from
// Claude (Anthropic), an AI assistant, and were reviewed, edited and run
// by the author. Study design, training labels and all reference labels
// are the author's own.
//
// Runs in the Google Earth Engine Code Editor. Training points (Section 7)
// are Imports drawn in the Code Editor and are not part of this file.
// =====================================================================


// ------------------------------------------------------------
// 0. SETTINGS
// ------------------------------------------------------------

// RUN_CLASSIFICATION:     Part 3 (classification, accuracy, exports)
// RUN_REFERENCE_LABELING: Part 4 labeling app (reads the asset maps from Section 16)
// RUN_FOOTPRINT_AREA:     Section 20 pond footprint areas (needs pond2019, pond2022, pond2024 imports)
var RUN_CLASSIFICATION = true;
var RUN_REFERENCE_LABELING = false;
var RUN_FOOTPRINT_AREA = false;

// Year shown in the Part 4 labeling app
var YEAR_TO_LABEL = 2019;

var FOLDER = 'Atacama_Lithium';
var ASSET_ROOT = 'projects/gist501b-remotesensingscience/assets/';


// ------------------------------------------------------------
// 1. STUDY AREA
// ------------------------------------------------------------

// AOI from the hydrogeological extent of the salar (halite nucleus +
// marginal zone; Herrera et al. 2024). UTM Zone 19 South (EPSG:32719), meters.
// [west, south, east, north]

var aoi = ee.Geometry.Rectangle(
  [545000, 7365000, 600000, 7425000],
  'EPSG:32719',
  false
);

Map.centerObject(aoi, 10);
Map.setOptions('SATELLITE');

// AOI boundary drawn as an outline
var aoiOutline = ee.Image().byte().paint({
  featureCollection: ee.FeatureCollection(aoi),
  color: 1,
  width: 2
});

Map.addLayer(aoiOutline, {palette: 'red'}, 'Study Area');


// ------------------------------------------------------------
// 2. STEEP-TERRAIN MASK
// ------------------------------------------------------------

// Pixels with slope of 8 degrees or more (mountains) are excluded.
// Alluvial fans are below the threshold and remain.

var slope = ee.Terrain.slope(ee.Image('USGS/SRTMGL1_003'));
var flat = slope.lt(8);

Map.addLayer(
  flat.selfMask().clip(aoi),
  {palette: 'yellow'},
  'Flat terrain mask',
  false
);


// ------------------------------------------------------------
// 3. SENTINEL-2 ANNUAL MEDIAN COMPOSITE
// ------------------------------------------------------------

// Sentinel-2 Level-2A surface reflectance (harmonized).
// Clouds masked with Cloud Score+ (cs >= 0.6).
// Annual median matches the annual AlphaEarth embeddings and
// smooths the seasonal pond color cycle.

var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');

// Blue, Green, Red, NIR, SWIR1, SWIR2
var spectralBands = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12'];

function maskLowQA(image) {
  var mask = image.select('cs').gte(0.6);
  return image.updateMask(mask);
}

function getAnnualComposite(year) {
  var start = ee.Date.fromYMD(year, 1, 1);
  var end   = start.advance(1, 'year');

  var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(aoi)
    .filterDate(start, end)
    .linkCollection(csPlus, ['cs'])
    .map(maskLowQA);

  print('S2 image count ' + year + ':', s2.size());

  // Sentinel-2 values are scaled by 10,000
  var composite = s2
    .select(spectralBands)
    .median()
    .divide(10000);

  // NDVI  = (NIR - Red)     / (NIR + Red)       vegetation
  // NDWI  = (Green - NIR)   / (Green + NIR)     open water
  // MNDWI = (Green - SWIR1) / (Green + SWIR1)   water vs bright salt
  var ndvi  = composite.normalizedDifference(['B8', 'B4']).rename('NDVI');
  var ndwi  = composite.normalizedDifference(['B3', 'B8']).rename('NDWI');
  var mndwi = composite.normalizedDifference(['B3', 'B11']).rename('MNDWI');

  return composite
    .addBands([ndvi, ndwi, mndwi])
    .updateMask(flat)
    .clip(aoi)
    .set('year', year);
}

var s2_2019 = getAnnualComposite(2019);
var s2_2022 = getAnnualComposite(2022);
var s2_2024 = getAnnualComposite(2024);


// ------------------------------------------------------------
// 4. ALPHAEARTH SATELLITE EMBEDDINGS
// ------------------------------------------------------------

// Google Satellite Embedding V1 (AlphaEarth Foundations).
// 64 bands per pixel (A00–A63), one image per calendar year.

function getEmbedding(year) {
  var start = ee.Date.fromYMD(year, 1, 1);
  var end   = start.advance(1, 'year');

  return ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
    .filterBounds(aoi)
    .filterDate(start, end)
    .mosaic()
    .updateMask(flat)
    .clip(aoi)
    .set('year', year);
}

var emb_2019 = getEmbedding(2019);
var emb_2022 = getEmbedding(2022);
var emb_2024 = getEmbedding(2024);

print('Embedding band count:', emb_2024.bandNames().size());


// ------------------------------------------------------------
// 5. VISUALIZATION PARAMETERS
// ------------------------------------------------------------

// True color: Red = B4, Green = B3, Blue = B2
var trueColor = {
  bands: ['B4', 'B3', 'B2'],
  min: 0.05,
  max: 0.45
};

// SWIR false color: Red = SWIR1, Green = NIR, Blue = Blue
// Brine ponds and lagoons appear dark; dry salt appears bright.
var swirFalseColor = {
  bands: ['B11', 'B8', 'B2'],
  min: 0.05,
  max: 0.50
};

// Six reference layers drawn only outside labeling mode
if (!RUN_REFERENCE_LABELING) {
  Map.addLayer(s2_2019, trueColor, '2019 True Color', false);
  Map.addLayer(s2_2022, trueColor, '2022 True Color', false);
  Map.addLayer(s2_2024, trueColor, '2024 True Color', true);

  Map.addLayer(s2_2019, swirFalseColor, '2019 SWIR False Color', false);
  Map.addLayer(s2_2022, swirFalseColor, '2022 SWIR False Color', false);
  Map.addLayer(s2_2024, swirFalseColor, '2024 SWIR False Color', false);
}


// =====================================================================
// PART 2: TRAINING DATA
// =====================================================================

// ------------------------------------------------------------
// 6. CLASS CODES AND PALETTE
// ------------------------------------------------------------

// 0 = Evaporation pond   (lined ponds, any brine stage, incl. drained ponds)
// 1 = Industrial         (plants, roads, yards, waste salt stockpiles)
// 2 = Halite nucleus     (rough natural salt crust)
// 3 = Marginal salar     (smoother silt / sulfate / carbonate flats, mudflat)
// 4 = Lagoon             (natural open water)
// 5 = Alluvium / rock    (alluvial fans and flat rock around the salar)

var classNames = ee.List(['Pond', 'Industrial', 'Halite', 'Marginal', 'Lagoon', 'Alluvium']);
var palette = ['#4fc3c7', '#9e9e9e', '#efe6cf', '#c49a6c', '#2b6cb0', '#8d8466'];
//              Pond       Industrial Halite     Marginal   Lagoon     Alluvium
//              teal       grey       off-white  tan        deep blue  olive-grey
var classVis = {min: 0, max: 5, palette: palette};


// ------------------------------------------------------------
// 7. TRAINING POINT IMPORTS
// ------------------------------------------------------------

// Point FeatureCollections from the Imports panel, each with a
// 'landcover' property holding the class code.
//
// Shared by all three years (stable classes):
//   halite (2), marginal (3), lagoon (4), alluvium (5)
//
// One layer per year (changing classes):
//   pond_19, pond_22, pond_24                    (0)
//   industrial_19, industrial_22, industrial_24  (1)


// ------------------------------------------------------------
// 8. MERGE TRAINING POINTS FOR EACH YEAR
// ------------------------------------------------------------

var stable = halite.merge(marginal).merge(lagoon).merge(alluvium);

var gcps_2019 = stable.merge(pond_19).merge(industrial_19);
var gcps_2022 = stable.merge(pond_22).merge(industrial_22);
var gcps_2024 = stable.merge(pond_24).merge(industrial_24);

print('2019 – points per class (all)', gcps_2019.aggregate_histogram('landcover'));
print('2022 – points per class (all)', gcps_2022.aggregate_histogram('landcover'));
print('2024 – points per class (all)', gcps_2024.aggregate_histogram('landcover'));


// ------------------------------------------------------------
// 9. CAP POINTS PER CLASS
// ------------------------------------------------------------

// At most 60 points per class per year, selected at random with a
// fixed seed, so no class dominates the Random Forest vote.

var MAX_PER_CLASS = 60;

function capPerClass(points, maxPerClass) {
  var classes = ee.List.sequence(0, 5);
  return ee.FeatureCollection(classes.map(function(c) {
    return points
      .filter(ee.Filter.eq('landcover', c))
      .randomColumn('r', 42)
      .sort('r')
      .limit(maxPerClass);
  })).flatten();
}

var train_2019 = capPerClass(gcps_2019, MAX_PER_CLASS);
var train_2022 = capPerClass(gcps_2022, MAX_PER_CLASS);
var train_2024 = capPerClass(gcps_2024, MAX_PER_CLASS);

print('2024 – points per class (capped)', train_2024.aggregate_histogram('landcover'));


// ------------------------------------------------------------
// 10. ALLUVIUM POINTS VS THE SLOPE MASK
// ------------------------------------------------------------

// Points on masked (steep) pixels are dropped during sampling.
// Red = on masked pixels, green = usable.

var alluviumChecked = flat.unmask(0).sampleRegions({
  collection: alluvium,
  scale: 10,
  geometries: true
});

Map.addLayer(alluviumChecked.filter(ee.Filter.eq('slope', 0)),
  {color: 'red'}, 'Alluvium – on masked pixels', false);
Map.addLayer(alluviumChecked.filter(ee.Filter.eq('slope', 1)),
  {color: 'lime'}, 'Alluvium – usable', false);

print('Usable alluvium points:',
  alluviumChecked.filter(ee.Filter.eq('slope', 1)).size());


// =====================================================================
// PART 3: CLASSIFICATION + SPATIAL BLOCK CROSS-VALIDATION
// Spectral (Sentinel-2) vs AlphaEarth embeddings, same points, same blocks
// =====================================================================

if (RUN_CLASSIFICATION) {

  // ------------------------------------------------------------
  // 11. SPATIAL BLOCKS
  // ------------------------------------------------------------

  // 5 km x 5 km blocks, each randomly assigned to one of 5 folds.
  // Every point inherits its block's fold, so test points are never
  // adjacent to training points.

  var BLOCK_SIZE = 5000;   // meters
  var N_FOLDS = 5;

  var blocks = aoi.coveringGrid(ee.Projection('EPSG:32719'), BLOCK_SIZE)
    .randomColumn('r', 7)
    .map(function(cell) {
      return cell.set('fold', ee.Number(cell.get('r')).multiply(N_FOLDS).floor());
    });

  Map.addLayer(
    blocks.style({color: 'white', fillColor: '00000000', width: 1}),
    {},
    'Spatial blocks (5 km)',
    false
  );

  var assignFold = function(points) {
    return points.map(function(pt) {
      var cell = blocks.filterBounds(pt.geometry()).first();
      return pt.set('fold', cell.get('fold'));
    });
  };


  // ------------------------------------------------------------
  // 12. SAMPLE PREDICTOR VALUES AT THE POINTS
  // ------------------------------------------------------------

  var samplePoints = function(image, points) {
    return image.sampleRegions({
      collection: points,
      properties: ['landcover', 'fold'],
      scale: 10,
      tileScale: 4
    });
  };


  // ------------------------------------------------------------
  // 13. SPATIAL BLOCK CROSS-VALIDATION
  // ------------------------------------------------------------

  // Each fold is predicted by a model trained on the other 4 folds.
  // All held-out predictions are pooled into one confusion matrix.

  var classOrder = ee.List.sequence(0, 5);

  var blockCV = function(samples, bandNames) {
    var folds = ee.List.sequence(0, N_FOLDS - 1);

    var predicted = ee.FeatureCollection(folds.map(function(f) {
      var train = samples.filter(ee.Filter.neq('fold', f));
      var test  = samples.filter(ee.Filter.eq('fold', f));

      var rf = ee.Classifier.smileRandomForest(100).train({
        features: train,
        classProperty: 'landcover',
        inputProperties: bandNames
      });

      return test.classify(rf);
    })).flatten();

    // GEE matrix: rows = reference, columns = predicted
    return predicted.errorMatrix('landcover', 'classification', classOrder);
  };

  var report = function(errorMatrix, label) {
    print(label + ' – Confusion Matrix:', errorMatrix);
    print(label + ' – Overall Accuracy:', errorMatrix.accuracy());
    print(label + ' – Kappa:', errorMatrix.kappa());
    print(label + " – Producer's Accuracy:", errorMatrix.producersAccuracy());
    print(label + " – User's Accuracy:", errorMatrix.consumersAccuracy());
  };


  // ------------------------------------------------------------
  // 14. BOTH MODELS FOR ONE YEAR
  // ------------------------------------------------------------

  var trainRF = function(samples, bandNames) {
    return ee.Classifier.smileRandomForest(100).train({
      features: samples,
      classProperty: 'landcover',
      inputProperties: bandNames
    });
  };

  var runYear = function(year, s2Image, embImage, points) {
    var pts = assignFold(points);

    var s2Samples  = samplePoints(s2Image, pts);
    var embSamples = samplePoints(embImage, pts);

    // Accuracy from spatial block CV
    var emS2  = blockCV(s2Samples, s2Image.bandNames());
    var emEmb = blockCV(embSamples, embImage.bandNames());

    report(emS2,  year + ' Spectral');
    report(emEmb, year + ' AlphaEarth');

    // Final maps: models trained on all points
    var mapS2  = s2Image.classify(trainRF(s2Samples, s2Image.bandNames()))
      .toByte().rename('landcover');
    var mapEmb = embImage.classify(trainRF(embSamples, embImage.bandNames()))
      .toByte().rename('landcover');

    Map.addLayer(mapS2,  classVis, year + ' Classified – Spectral', false);
    Map.addLayer(mapEmb, classVis, year + ' Classified – AlphaEarth', false);

    return {year: year, mapS2: mapS2, mapEmb: mapEmb, emS2: emS2, emEmb: emEmb};
  };


  // ------------------------------------------------------------
  // 15. ALL THREE YEARS
  // ------------------------------------------------------------

  var result_2019 = runYear(2019, s2_2019, emb_2019, train_2019);
  var result_2022 = runYear(2022, s2_2022, emb_2022, train_2022);
  var result_2024 = runYear(2024, s2_2024, emb_2024, train_2024);


  // ------------------------------------------------------------
  // 16. EXPORTS
  // ------------------------------------------------------------

  // Classified maps to Google Drive (255 = masked / no data)
  var exportMap = function(img, name) {
    Export.image.toDrive({
      image: img.unmask(255).toByte(),
      description: name,
      folder: FOLDER,
      fileNamePrefix: name,
      region: aoi,
      scale: 10,
      crs: 'EPSG:32719',
      maxPixels: 1e13
    });
  };

  [result_2019, result_2022, result_2024].forEach(function(r) {
    exportMap(r.mapS2,  'class_' + r.year + '_spectral');
    exportMap(r.mapEmb, 'class_' + r.year + '_alphaearth');
  });

  // Final (AlphaEarth) maps as Earth Engine assets, read by Part 4
  [result_2019, result_2022, result_2024].forEach(function(r) {
    Export.image.toAsset({
      image: r.mapEmb.unmask(255).toByte(),
      description: 'asset_class_' + r.year + '_alphaearth',
      assetId: ASSET_ROOT + 'class_' + r.year + '_alphaearth',
      region: aoi,
      scale: 10,
      crs: 'EPSG:32719',
      pyramidingPolicy: {'.default': 'mode'},
      maxPixels: 1e13
    });
  });

  // Accuracy table: one row per year x model
  var accuracyRow = function(em, year, model) {
    return ee.Feature(null, {
      year: year,
      model: model,
      overall: em.accuracy(),
      kappa: em.kappa(),
      producers: em.producersAccuracy(),
      users: em.consumersAccuracy(),
      matrix: em.array()
    });
  };

  var accuracyTable = ee.FeatureCollection([
    accuracyRow(result_2019.emS2,  2019, 'spectral'),
    accuracyRow(result_2019.emEmb, 2019, 'alphaearth'),
    accuracyRow(result_2022.emS2,  2022, 'spectral'),
    accuracyRow(result_2022.emEmb, 2022, 'alphaearth'),
    accuracyRow(result_2024.emS2,  2024, 'spectral'),
    accuracyRow(result_2024.emEmb, 2024, 'alphaearth')
  ]);

  Export.table.toDrive({
    collection: accuracyTable,
    description: 'accuracy_block_cv',
    folder: FOLDER,
    fileNamePrefix: 'accuracy_block_cv',
    fileFormat: 'CSV'
  });
}


// =====================================================================
// PART 4: REFERENCE SAMPLE FOR POND AREA (Olofsson et al. 2014)
// Stratified random sample on the final (AlphaEarth) map, labeled blind
// as pond / not pond on the same year's imagery.
// =====================================================================

// EXPORT_REFERENCE_SAMPLES: creates the sample-point and stratum-count
// export tasks for all three years. The labeling app reads the saved points.
var EXPORT_REFERENCE_SAMPLES = false;

var finalMaps = {
  2019: ee.Image(ASSET_ROOT + 'class_2019_alphaearth'),
  2022: ee.Image(ASSET_ROOT + 'class_2022_alphaearth'),
  2024: ee.Image(ASSET_ROOT + 'class_2024_alphaearth')
};

var composites = {2019: s2_2019, 2022: s2_2022, 2024: s2_2024};


// ------------------------------------------------------------
// 17. STRATA FROM THE FINAL (ALPHAEARTH) MAP
// ------------------------------------------------------------

// 1 = mapped pond
// 2 = not pond, within 300 m of a mapped pond
// 3 = all other pixels
// 255 in the map = masked / no data

function getStrata(year) {
  var finalMap = finalMaps[year].updateMask(finalMaps[year].neq(255));
  var pond = finalMap.eq(0);
  var nearPond = pond.focalMax({radius: 30, kernelType: 'square', units: 'pixels'});

  return ee.Image(3)
    .where(nearPond.and(pond.not()), 2)
    .where(pond, 1)
    .updateMask(finalMap.mask())
    .rename('stratum')
    .toByte();
}


// ------------------------------------------------------------
// 18. STRATIFIED RANDOM SAMPLE (50 / 50 / 30) AND STRATUM COUNTS
// ------------------------------------------------------------

if (EXPORT_REFERENCE_SAMPLES) {
  [2019, 2022, 2024].forEach(function(year) {
    var strata = getStrata(year);

    var refPoints = strata.stratifiedSample({
      numPoints: 0,
      classBand: 'stratum',
      region: aoi,
      scale: 10,
      classValues: [1, 2, 3],
      classPoints: [50, 50, 30],
      seed: year,
      geometries: true,
      tileScale: 16
    });

    var refList = refPoints.toList(200);
    var refIndexed = ee.FeatureCollection(
      ee.List.sequence(0, refPoints.size().subtract(1)).map(function(i) {
        return ee.Feature(refList.get(i)).set('idx', ee.Number(i).int(), 'year', year);
      })
    );

    // Sample points saved as an asset (read by the labeling app)
    Export.table.toAsset({
      collection: refIndexed,
      description: 'refpoints_' + year,
      assetId: ASSET_ROOT + 'refpoints_' + year
    });

    // Pixel count per stratum (area weights)
    var stratumCounts = strata.reduceRegion({
      reducer: ee.Reducer.frequencyHistogram(),
      geometry: aoi,
      scale: 10,
      maxPixels: 1e13,
      tileScale: 16
    });

    Export.table.toDrive({
      collection: ee.FeatureCollection([ee.Feature(null, stratumCounts).set('year', year)]),
      description: 'strata_counts_' + year,
      folder: FOLDER,
      fileNamePrefix: 'strata_counts_' + year,
      fileFormat: 'CSV'
    });
  });
}


// ------------------------------------------------------------
// 19. LABELING APP
// ------------------------------------------------------------

// Only the selected year's imagery is displayed; map class, stratum
// and training-point imports are not shown.

if (RUN_REFERENCE_LABELING) {

  Map.drawingTools().layers().forEach(function(layer) {
    layer.setShown(false);
  });

  // Plain road basemap, so unloaded tiles do not show recent high-resolution imagery
  Map.setOptions('ROADMAP');

  var refIndexed = ee.FeatureCollection(ASSET_ROOT + 'refpoints_' + YEAR_TO_LABEL);
  var refList = refIndexed.sort('idx').toList(200);

  Map.addLayer(composites[YEAR_TO_LABEL], trueColor, 'LABEL ' + YEAR_TO_LABEL + ' True Color');
  Map.addLayer(composites[YEAR_TO_LABEL], swirFalseColor, 'LABEL ' + YEAR_TO_LABEL + ' SWIR', false);

  var marker = ui.Map.Layer(
    ee.FeatureCollection([]).style({color: 'red'}),
    {},
    'Current point'
  );
  Map.layers().add(marker);

  var labels = {};     // idx -> 1 (pond), 0 (not pond), 9 (unsure)
  var current = 0;
  var total = 0;

  var status = ui.Label('Loading points…');

  var show = function(i) {
    var f = ee.Feature(refList.get(i));
    Map.centerObject(f.geometry(), 15);
    marker.setEeObject(
      ee.FeatureCollection([f]).style({
        color: 'red',
        pointSize: 10,
        pointShape: 'circle',
        fillColor: '00000000',
        width: 2
      })
    );
    status.setValue('Point ' + (i + 1) + ' of ' + total +
      '   |   labeled: ' + Object.keys(labels).length);
  };

  var record = function(value) {
    labels[current] = value;
    if (current < total - 1) {
      current = current + 1;
      show(current);
    } else {
      status.setValue('All ' + total + ' points labeled.');
    }
  };

  // Labels exported as a CSV table
  var exportLabels = function() {
    var labelDict = ee.Dictionary(labels);

    var labeled = refIndexed.map(function(f) {
      var key = ee.Number(f.get('idx')).format('%d');
      return f.set('ref_pond', labelDict.get(key, -1));
    });

    Export.table.toDrive({
      collection: labeled,
      description: 'reference_' + YEAR_TO_LABEL,
      folder: FOLDER,
      fileNamePrefix: 'reference_' + YEAR_TO_LABEL,
      fileFormat: 'CSV'
    });

    status.setValue('Export task created (Tasks tab).');
  };

  var panel = ui.Panel({
    widgets: [
      ui.Label('Reference labeling – ' + YEAR_TO_LABEL, {fontWeight: 'bold'}),
      ui.Label('Is the pixel under the red circle a POND in ' + YEAR_TO_LABEL + '?'),
      status,
      ui.Button('Pond (1)',     function() { record(1); }),
      ui.Button('Not pond (0)', function() { record(0); }),
      ui.Button('Unsure (9)',   function() { record(9); }),
      ui.Button('← Back',       function() { if (current > 0) { current = current - 1; show(current); } }),
      ui.Button('Export labels', exportLabels)
    ],
    style: {position: 'bottom-left', width: '280px'}
  });
  Map.add(panel);

  // Errors are shown in the panel and the Console
  refIndexed.size().evaluate(function(n, error) {
    if (error) {
      status.setValue('Error: ' + error);
      print('Reference sample error:', error);
      return;
    }
    total = n;
    show(0);
  });
}

// ------------------------------------------------------------
// 20. POND FOOTPRINT (DIGITIZED POLYGONS)
// ------------------------------------------------------------

// Pond grid centres (UTM 19S)
var gridNorth   = ee.Geometry.Point([566500, 7403800], 'EPSG:32719');
var gridCentral = ee.Geometry.Point([562150, 7396240], 'EPSG:32719');
var gridSouth   = ee.Geometry.Point([569170, 7385330], 'EPSG:32719');

if (RUN_FOOTPRINT_AREA) {
  // Digitized footprints: outer dike of each pond grid, internal dikes and
  // drained ponds included; plants, stockpiles and outside roads excluded
  var footprints = {'2019': pond2019, '2022': pond2022, '2024': pond2024};

  var footprintAreas = ee.FeatureCollection(Object.keys(footprints).map(function(y) {
    var areaKm2 = footprints[y].geometry().area(1).divide(1e6);
    print(y + ' pond footprint (km²)', areaKm2);
    return ee.Feature(null, {year: Number(y), footprint_km2: areaKm2});
  }));

  Export.table.toDrive({
    collection: footprintAreas,
    description: 'pond_footprint_areas',
    folder: FOLDER,
    fileFormat: 'CSV'
  });

  Object.keys(footprints).forEach(function(y) {
    Export.table.toDrive({
      collection: footprints[y].map(function(f) { return f.set('year', Number(y)); }),
      description: 'pond_footprint_' + y,
      folder: FOLDER,
      fileFormat: 'GeoJSON'
    });
  });
}
