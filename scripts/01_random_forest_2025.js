/************************************************************
 * PAPUA SELATAN 2025 RANDOM FOREST
 ************************************************************/


// 1. LOAD CITRA

var assetId =
  'projects/focus-infusion-513017-t1/assets/S2_PapuaSelatan_2025';

var raw = ee.Image(assetId);

var s2 = raw.select(
  ['b1', 'b2', 'b3', 'b4', 'b5', 'b6'],
  ['B2', 'B3', 'B4', 'B8', 'B11', 'B12']
);

var reflectance = s2.multiply(0.0001);

var roi = raw.geometry();

Map.centerObject(roi, 6);


// 2. SPECTRAL INDICES

var ndvi = reflectance
  .normalizedDifference(['B8', 'B4'])
  .rename('NDVI');

var ndbi = reflectance
  .normalizedDifference(['B11', 'B8'])
  .rename('NDBI');

var ndwi = reflectance
  .normalizedDifference(['B3', 'B8'])
  .rename('NDWI');

var ndmi = reflectance
  .normalizedDifference(['B8', 'B11'])
  .rename('NDMI');

var savi = reflectance.expression(
  '1.5 * (nir - red) / (nir + red + 0.5)',
  {
    nir: reflectance.select('B8'),
    red: reflectance.select('B4')
  }
).rename('SAVI');

var evi = reflectance.expression(
  '2.5 * (nir - red) / ' +
  '(nir + 6 * red - 7.5 * blue + 1)',
  {
    nir: reflectance.select('B8'),
    red: reflectance.select('B4'),
    blue: reflectance.select('B2')
  }
).rename('EVI');

var bsi = reflectance.expression(
  '((swir + red) - (nir + blue)) / ' +
  '((swir + red) + (nir + blue))',
  {
    swir: reflectance.select('B11'),
    red: reflectance.select('B4'),
    nir: reflectance.select('B8'),
    blue: reflectance.select('B2')
  }
).rename('BSI');

var nbr = reflectance
  .normalizedDifference(['B8', 'B12'])
  .rename('NBR');

var mndwi = reflectance
  .normalizedDifference(['B3', 'B11'])
  .rename('MNDWI');

var gndvi = reflectance
  .normalizedDifference(['B8', 'B3'])
  .rename('GNDVI');

var features = reflectance
  .addBands([
    ndvi,
    ndbi,
    ndwi,
    ndmi,
    savi,
    evi,
    bsi,
    nbr,
    mndwi,
    gndvi
  ])
  .clip(roi);

var featureBands = features.bandNames();

print('Feature bands:', featureBands);


// 3. DYNAMIC WORLD LABEL

var probabilityBands = [
  'water',
  'trees',
  'grass',
  'flooded_vegetation',
  'crops',
  'shrub_and_scrub',
  'built',
  'bare',
  'snow_and_ice'
];

var dwCollection = ee.ImageCollection(
  'GOOGLE/DYNAMICWORLD/V1'
)
  .filterBounds(roi)
  .filterDate('2025-07-01', '2025-12-04')
  .select(probabilityBands);

print('Dynamic World image count:', dwCollection.size());

var dwProbability = dwCollection
  .median()
  .clip(roi);

var dwLabel = dwProbability
  .toArray()
  .arrayArgmax()
  .arrayGet([0])
  .rename('label')
  .toByte();


// 4. CONFIDENCE THRESHOLD

var classThresholds = [
  0.65,
  0.65,
  0.65,
  0.65,
  0.65,
  0.50,
  0.65,
  0.50
];

var validMask = ee.Image(0).eq(1);

for (var c = 0; c < 8; c++) {

  var classProbability = dwProbability
    .select(probabilityBands[c]);

  var classMask = dwLabel.eq(c)
    .and(classProbability.gte(classThresholds[c]));

  validMask = validMask.or(classMask);
}

var confidentLabel = dwLabel
  .updateMask(validMask)
  .rename('label')
  .toByte();


// 5. SAMPLING

var trainingImage = features
  .addBands(confidentLabel)
  .updateMask(confidentLabel.mask());

var classValues = [0, 1, 2, 3, 4, 5, 6, 7];

var classPoints = [
  250,
  250,
  250,
  250,
  250,
  200,
  250,
  200
];

var samples = trainingImage.stratifiedSample({
  numPoints: 250,
  classBand: 'label',
  region: roi,
  scale: 100,
  classValues: classValues,
  classPoints: classPoints,
  seed: 2025,
  dropNulls: true,
  tileScale: 16,
  geometries: false
});

print('Total samples:', samples.size());

print(
  'Sample distribution:',
  samples.aggregate_histogram('label')
);


// 6. TRAINING DAN TESTING

var samplesRandom = samples.randomColumn(
  'random',
  2025
);

var trainingSamples = samplesRandom
  .filter(ee.Filter.lt('random', 0.7));

var testingSamples = samplesRandom
  .filter(ee.Filter.gte('random', 0.7));

print('Training samples:', trainingSamples.size());
print('Testing samples:', testingSamples.size());

print(
  'Training distribution:',
  trainingSamples.aggregate_histogram('label')
);

print(
  'Testing distribution:',
  testingSamples.aggregate_histogram('label')
);

print(
  'Training histogram:',
  trainingSamples.aggregate_histogram('label')
);

print(
  'Testing histogram:',
  testingSamples.aggregate_histogram('label')
);


// 7. RANDOM FOREST

var rf = ee.Classifier.smileRandomForest(
  300,
  null,
  2,
  0.7,
  250,
  2025
).train({
  features: trainingSamples,
  classProperty: 'label',
  inputProperties: featureBands
});

print('Random Forest model:', rf);


// 8. EVALUASI

var tested = testingSamples.classify(rf);

var confusionMatrix = tested.errorMatrix(
  'label',
  'classification',
  classValues
);

print('Confusion Matrix:', confusionMatrix);

var overallAccuracy = confusionMatrix.accuracy();

var kappa = confusionMatrix.kappa();

var producerAccuracy = confusionMatrix.producersAccuracy();

var userAccuracy = confusionMatrix.consumersAccuracy();

print('Overall Accuracy:', overallAccuracy);
print('Kappa:', kappa);
print('Producer Accuracy:', producerAccuracy);
print('User Accuracy:', userAccuracy);


// 9. PRECISION, RECALL, F1

var matrix = ee.Array(confusionMatrix.array());

var diagonal = matrix.matrixDiagonal();

var rowTotals = matrix.reduce(
  ee.Reducer.sum(),
  [1]
).project([0]);

var columnTotals = matrix.reduce(
  ee.Reducer.sum(),
  [0]
).project([1]);

var precision = diagonal.divide(columnTotals);

var recall = diagonal.divide(rowTotals);

var f1 = precision
  .multiply(recall)
  .multiply(2)
  .divide(precision.add(recall));

var metricNames = [
  'Water',
  'Trees',
  'Grass',
  'Flooded vegetation',
  'Crops',
  'Shrub and scrub',
  'Built area',
  'Bare ground'
];

var metricTable = ee.FeatureCollection(
  ee.List.sequence(0, 7).map(function(i) {

    i = ee.Number(i);

    return ee.Feature(null, {
      'Class ID': i,
      'Class': ee.List(metricNames).get(i),
      'Precision': precision.get([i]),
      'Recall': recall.get([i]),
      'F1-score': f1.get([i])
    });
  })
);

print('Precision, Recall, F1-score:', metricTable);


// 10. FEATURE IMPORTANCE

var importance = ee.Dictionary(
  rf.explain().get('importance')
);

print('Feature Importance:', importance);


// 11. CLASSIFICATION MAP

var classified = features
  .classify(rf)
  .rename('classification')
  .toByte()
  .clip(roi);

var palette = [
  '419BDF',
  '397D49',
  '88B053',
  '7A87C6',
  'E5C34B',
  'DFC35A',
  'C4281B',
  'A59B8F'
];

Map.addLayer(
  classified,
  {
    min: 0,
    max: 7,
    palette: palette
  },
  'Papua Selatan 2025 Random Forest',
  true
);


// 12. LEGENDA

var classNames = [
  'Water',
  'Trees',
  'Grass',
  'Flooded vegetation',
  'Crops',
  'Shrub and scrub',
  'Built area',
  'Bare ground'
];

print('Class legend:', ee.Dictionary({
  0: 'Water',
  1: 'Trees',
  2: 'Grass',
  3: 'Flooded vegetation',
  4: 'Crops',
  5: 'Shrub and scrub',
  6: 'Built area',
  7: 'Bare ground'
}));

var legend = ui.Panel({
  style: {
    position: 'bottom-left',
    padding: '8px 12px',
    backgroundColor: 'white'
  }
});

legend.add(ui.Label({
  value: 'Papua Selatan 2025 Random Forest',
  style: {
    fontWeight: 'bold',
    fontSize: '13px',
    margin: '0 0 8px 0'
  }
}));

for (var i = 0; i < classNames.length; i++) {

  var colorBox = ui.Label({
    style: {
      backgroundColor: '#' + palette[i],
      padding: '8px',
      margin: '0 8px 4px 0'
    }
  });

  var description = ui.Label({
    value: classNames[i],
    style: {
      margin: '0 0 4px 0',
      fontSize: '12px'
    }
  });

  legend.add(ui.Panel({
    widgets: [colorBox, description],
    layout: ui.Panel.Layout.Flow('horizontal')
  }));
}

Map.add(legend);


// 13. LUAS AREA PER KELAS

var areaImage = ee.Image.pixelArea()
  .divide(10000)
  .rename('area_ha')
  .addBands(classified);

var areaStats = areaImage.reduceRegion({
  reducer: ee.Reducer.sum().group({
    groupField: 1,
    groupName: 'class'
  }),
  geometry: roi,
  scale: 10,
  maxPixels: 1e13,
  tileScale: 16
});

var areaGroups = ee.List(areaStats.get('groups'));

var areaTable = ee.FeatureCollection(
  areaGroups.map(function(item) {

    var group = ee.Dictionary(item);

    var classId = ee.Number(group.get('class'));

    var areaHa = ee.Number(group.get('sum'));

    var areaKm2 = areaHa.divide(100);

    return ee.Feature(null, {
      'Class ID': classId,
      'Class': ee.List(classNames).get(classId),
      'Luas (ha)': areaHa,
      'Luas (km2)': areaKm2
    });
  })
);

print('Luas area per kelas:', areaTable);


// 14. EXPORT PETA TIFF

Export.image.toDrive({
  image: classified,
  description: 'PapuaSelatan_2025_RF',
  folder: 'GEE_Export',
  fileNamePrefix: 'PapuaSelatan_2025_RF',
  region: roi,
  scale: 10,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF'
});
