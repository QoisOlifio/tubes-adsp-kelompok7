// PAPUA SELATAN 2025 DECISION TREE

// 1. LOAD SENTINEL-2

var raw = ee.Image(
  'projects/focus-infusion-513017-t1/assets/S2_PapuaSelatan_2025'
);

var roi = raw.geometry();

var image = raw.select(
  ['b1', 'b2', 'b3', 'b4', 'b5', 'b6'],
  ['B2', 'B3', 'B4', 'B8', 'B11', 'B12']
).multiply(0.0001);


// 2. SPECTRAL INDICES

var ndvi = image.normalizedDifference(['B8', 'B4'])
  .rename('NDVI');

var ndbi = image.normalizedDifference(['B11', 'B8'])
  .rename('NDBI');

var ndwi = image.normalizedDifference(['B3', 'B8'])
  .rename('NDWI');

var ndmi = image.normalizedDifference(['B8', 'B11'])
  .rename('NDMI');

var savi = image.expression(
  '1.5 * ((NIR - RED) / (NIR + RED + 0.5))',
  {
    NIR: image.select('B8'),
    RED: image.select('B4')
  }
).rename('SAVI');

var evi = image.expression(
  '2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))',
  {
    NIR: image.select('B8'),
    RED: image.select('B4'),
    BLUE: image.select('B2')
  }
).rename('EVI');

var bsi = image.expression(
  '((SWIR + RED) - (NIR + BLUE)) / ' +
  '((SWIR + RED) + (NIR + BLUE))',
  {
    SWIR: image.select('B11'),
    RED: image.select('B4'),
    NIR: image.select('B8'),
    BLUE: image.select('B2')
  }
).rename('BSI');

var nbr = image.normalizedDifference(['B8', 'B12'])
  .rename('NBR');

var mndwi = image.normalizedDifference(['B3', 'B11'])
  .rename('MNDWI');

var gndvi = image.normalizedDifference(['B8', 'B3'])
  .rename('GNDVI');

var features = image.addBands([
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
]).clip(roi);

var featureBands = features.bandNames();

print('Feature bands:', featureBands);


// 3. DYNAMIC WORLD

var dwCollection = ee.ImageCollection(
  'GOOGLE/DYNAMICWORLD/V1'
)
.filterBounds(roi)
.filterDate('2025-07-01', '2025-12-04');

print('Dynamic World image count:', dwCollection.size());


// 4. LABEL DARI MODE DYNAMIC WORLD

var label = dwCollection
  .select('label')
  .reduce(ee.Reducer.mode())
  .rename('label')
  .clip(roi);


// 5. CONFIDENCE SESUAI LABEL KELAS

var dwProbability = dwCollection
  .select([
    'water',
    'trees',
    'grass',
    'flooded_vegetation',
    'crops',
    'shrub_and_scrub',
    'built',
    'bare',
    'snow_and_ice'
  ])
  .median()
  .clip(roi);

var confidence = ee.Image(0)
  .where(label.eq(0), dwProbability.select('water'))
  .where(label.eq(1), dwProbability.select('trees'))
  .where(label.eq(2), dwProbability.select('grass'))
  .where(label.eq(3), dwProbability.select('flooded_vegetation'))
  .where(label.eq(4), dwProbability.select('crops'))
  .where(label.eq(5), dwProbability.select('shrub_and_scrub'))
  .where(label.eq(6), dwProbability.select('built'))
  .where(label.eq(7), dwProbability.select('bare'))
  .rename('confidence');

var confidenceMask = label.eq(0).and(confidence.gte(0.65))
  .or(label.eq(1).and(confidence.gte(0.65)))
  .or(label.eq(2).and(confidence.gte(0.65)))
  .or(label.eq(3).and(confidence.gte(0.65)))
  .or(label.eq(4).and(confidence.gte(0.65)))
  .or(label.eq(5).and(confidence.gte(0.50)))
  .or(label.eq(6).and(confidence.gte(0.65)))
  .or(label.eq(7).and(confidence.gte(0.50)));

var trainingImage = features
  .addBands(label)
  .updateMask(confidenceMask);


// 6. STRATIFIED SAMPLING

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


// 7. TRAIN-TEST SPLIT

var samplesRandom = samples.randomColumn('random', 2025);

var training = samplesRandom.filter(
  ee.Filter.lt('random', 0.7)
);

var testing = samplesRandom.filter(
  ee.Filter.gte('random', 0.7)
);

print('Training samples:', training.size());
print('Testing samples:', testing.size());

print(
  'Training distribution:',
  training.aggregate_histogram('label')
);

print(
  'Testing distribution:',
  testing.aggregate_histogram('label')
);


// 8. DECISION TREE (CART)

var dt = ee.Classifier.smileCart(
  250,
  2
).train({
  features: training,
  classProperty: 'label',
  inputProperties: featureBands
});

print('Decision Tree model:', dt);


// 9. PREDIKSI DECISION TREE

var classified = features
  .classify(dt)
  .rename('classification')
  .clip(roi);


// 10. EVALUASI MODEL

var testingClassified = testing.classify(dt);

var confusionMatrix = testingClassified.errorMatrix(
  'label',
  'classification',
  classValues
);

print('Confusion Matrix:', confusionMatrix);

print(
  'Overall Accuracy:',
  confusionMatrix.accuracy()
);

print(
  'Kappa:',
  confusionMatrix.kappa()
);

print(
  'Producer Accuracy:',
  confusionMatrix.producersAccuracy()
);

print(
  'User Accuracy:',
  confusionMatrix.consumersAccuracy()
);


// 11. TRAINING DAN TESTING HISTOGRAM

print(
  'Training histogram:',
  training.aggregate_histogram('label')
);

print(
  'Testing histogram:',
  testing.aggregate_histogram('label')
);


// 12. FEATURE IMPORTANCE

print(
  'Feature Importance:',
  dt.explain().get('importance')
);


// 13. CLASS LEGEND

var classNames = ee.Dictionary({
  0: 'Water',
  1: 'Trees',
  2: 'Grass',
  3: 'Flooded vegetation',
  4: 'Crops',
  5: 'Shrub and scrub',
  6: 'Built area',
  7: 'Bare ground'
});

print('Class legend:', classNames);


// 14. VISUALISASI PETA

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

Map.centerObject(roi, 7);

Map.addLayer(
  classified,
  {
    min: 0,
    max: 7,
    palette: palette
  },
  'Decision Tree Land Cover 2025'
);


// 15. LUAS AREA PER KELAS

var areaImage = ee.Image.pixelArea()
  .divide(10000)
  .rename('area_ha')
  .addBands(
    classified.rename('class_id')
  );

var areaResult = areaImage.reduceRegion({
  reducer: ee.Reducer.sum().group({
    groupField: 1,
    groupName: 'class_id'
  }),
  geometry: roi,
  scale: 100,
  maxPixels: 1e13,
  tileScale: 16
});

print('Luas area per kelas (ha):', areaResult);


// 16. TABEL LUAS AREA

var areaGroups = ee.List(areaResult.get('groups'));

var areaTable = ee.FeatureCollection(
  areaGroups.map(function(item) {
    item = ee.Dictionary(item);

    var classId = ee.Number(item.get('class_id'));
    var areaHa = ee.Number(item.get('sum'));

    return ee.Feature(null, {
      'Kelas': classId,
      'Luas_ha': areaHa,
      'Luas_km2': areaHa.divide(100)
    });
  })
);

print('Tabel luas kelas (ha dan km²):', areaTable);


// 17. EXPORT PETA KLASIFIKASI

Export.image.toDrive({
  image: classified.toInt8(),
  description: 'PapuaSelatan_2025_DT_Map',
  fileNamePrefix: 'PapuaSelatan_2025_DT_Map',
  folder: 'GEE_Export',
  region: roi,
  scale: 10,
  maxPixels: 1e13
});
