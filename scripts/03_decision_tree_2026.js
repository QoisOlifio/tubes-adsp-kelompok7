// PAPUA SELATAN 2026 DECISION TREE

// 1. LOAD CITRA

var assetId =
  'projects/focus-infusion-513017-t1/assets/S2_PapuaSelatan_2026_JulDec';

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


// 3. DYNAMIC WORLD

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
  .filterDate('2026-07-01', '2027-01-01')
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
  0.60,
  0.60,
  0.35,
  0.45,
  0.35,
  0.25,
  0.55,
  0.25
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


// 5. TRAINING IMAGE

var trainingImage = features
  .addBands(confidentLabel)
  .updateMask(confidentLabel.mask());


// 6. STRATIFIED SAMPLING

var classValues = [0, 1, 2, 3, 4, 5, 6, 7];

var classPoints = [
  250,
  250,
  300,
  250,
  300,
  400,
  250,
  400
];

var samples = trainingImage.stratifiedSample({
  numPoints: 250,
  classBand: 'label',
  region: roi,
  scale: 100,
  classValues: classValues,
  classPoints: classPoints,
  seed: 2026,
  dropNulls: true,
  tileScale: 16,
  geometries: false
});

print('Total samples:', samples.size());

print(
  'Sample distribution:',
  samples.aggregate_histogram('label')
);


// 7. TRAIN TEST SPLIT

var samplesRandom = samples.randomColumn('random', 2026);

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


// 8. DECISION TREE CART

var dt = ee.Classifier.smileCart(
  250,
  2
).train({
  features: training,
  classProperty: 'label',
  inputProperties: featureBands
});

print('Decision Tree model:', dt);


// 9. CLASSIFICATION

var classified = features
  .classify(dt)
  .rename('classification')
  .clip(roi);


// 10. EVALUATION

var testResult = testing.classify(dt);

var confusionMatrix = testResult.errorMatrix(
  'label',
  'classification',
  classValues
);

print('Confusion Matrix:', confusionMatrix);

print('Overall Accuracy:', confusionMatrix.accuracy());

print('Kappa:', confusionMatrix.kappa());

print('Producer Accuracy:', confusionMatrix.producersAccuracy());

print('User Accuracy:', confusionMatrix.consumersAccuracy());


// 11. FEATURE IMPORTANCE

var importance = ee.Dictionary(
  dt.explain().get('importance')
);

print('Feature Importance:', importance);


// 12. CLASS LEGEND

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
  '0': 'Water',
  '1': 'Trees',
  '2': 'Grass',
  '3': 'Flooded vegetation',
  '4': 'Crops',
  '5': 'Shrub and scrub',
  '6': 'Built area',
  '7': 'Bare ground'
}));


// 13. VISUALIZATION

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
  reflectance,
  {
    bands: ['B4', 'B3', 'B2'],
    min: 0.02,
    max: 0.30,
    gamma: 1.2
  },
  'Sentinel-2 RGB',
  false
);

Map.addLayer(
  confidentLabel,
  {
    min: 0,
    max: 7,
    palette: palette
  },
  'Dynamic World Labels',
  false
);

Map.addLayer(
  classified,
  {
    min: 0,
    max: 7,
    palette: palette
  },
  'Decision Tree Papua Selatan 2026',
  true
);


// 14. AREA PER CLASS

var areaImage = ee.Image.pixelArea()
  .divide(10000)
  .rename('area_ha')
  .addBands(classified.rename('class_id'));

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

var groups = ee.List(areaResult.get('groups'));

var areaTable = ee.FeatureCollection(
  groups.map(function(item) {
    item = ee.Dictionary(item);

    var classId = ee.Number(item.get('class_id'));
    var areaHa = ee.Number(item.get('sum'));

    return ee.Feature(null, {
      'Kelas': classId,
      'Nama kelas': ee.List(classNames).get(classId),
      'Luas (ha)': areaHa,
      'Luas (km2)': areaHa.divide(100)
    });
  })
);

print('Luas area per kelas:', areaTable);


// 15. EXPORT CLASSIFICATION TIFF

Export.image.toDrive({
  image: classified.toByte(),
  description: 'PapuaSelatan_2026_DecisionTree',
  folder: 'GEE_Export',
  fileNamePrefix: 'PapuaSelatan_2026_DecisionTree',
  region: roi,
  scale: 10,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF'
});
