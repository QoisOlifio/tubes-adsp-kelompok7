/************************************************************
 * PAPUA SELATAN (2026) RANDOM FOREST
 ************************************************************/


// 1. LOAD CITRA

var raw = ee.Image(
  'projects/focus-infusion-513017-t1/assets/S2_PapuaSelatan_2026_JulDec'
);

var roi = raw.geometry();

var image = raw.select(
  ['b1', 'b2', 'b3', 'b4', 'b5', 'b6'],
  ['B2', 'B3', 'B4', 'B8', 'B11', 'B12']
).multiply(0.0001);

Map.centerObject(roi, 7);


// 2. SPECTRAL INDICES

var ndvi = image
  .normalizedDifference(['B8', 'B4'])
  .rename('NDVI');

var ndbi = image
  .normalizedDifference(['B11', 'B8'])
  .rename('NDBI');

var ndwi = image
  .normalizedDifference(['B3', 'B8'])
  .rename('NDWI');

var ndmi = image
  .normalizedDifference(['B8', 'B11'])
  .rename('NDMI');

var savi = image.expression(
  '1.5 * ((NIR - RED) / (NIR + RED + 0.5))',
  {
    NIR: image.select('B8'),
    RED: image.select('B4')
  }
).rename('SAVI');

var evi = image.expression(
  '2.5 * ((NIR - RED) / ' +
  '(NIR + 6 * RED - 7.5 * BLUE + 1))',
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

var nbr = image
  .normalizedDifference(['B8', 'B12'])
  .rename('NBR');

var mndwi = image
  .normalizedDifference(['B3', 'B11'])
  .rename('MNDWI');

var gndvi = image
  .normalizedDifference(['B8', 'B3'])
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
  .filterDate('2026-07-01', '2027-01-01');

print('Dynamic World image count:', dwCollection.size());


// 4. LABEL DAN CONFIDENCE

var label = dwCollection
  .select('label')
  .reduce(ee.Reducer.mode())
  .rename('label')
  .clip(roi);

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

var dwProbability = dwCollection
  .select(probabilityBands)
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

var confidenceMask = label.eq(0).and(confidence.gte(0.60))
  .or(label.eq(1).and(confidence.gte(0.60)))
  .or(label.eq(2).and(confidence.gte(0.35)))
  .or(label.eq(3).and(confidence.gte(0.45)))
  .or(label.eq(4).and(confidence.gte(0.35)))
  .or(label.eq(5).and(confidence.gte(0.25)))
  .or(label.eq(6).and(confidence.gte(0.55)))
  .or(label.eq(7).and(confidence.gte(0.25)));

var trainingImage = features
  .addBands(label)
  .updateMask(confidenceMask);


// 5. SAMPLING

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


// 6. TRAINING DAN TESTING

var samplesRandom = samples.randomColumn(
  'random',
  2026
);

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

print(
  'Training histogram:',
  training.aggregate_histogram('label')
);

print(
  'Testing histogram:',
  testing.aggregate_histogram('label')
);


// 7. RANDOM FOREST

var rf = ee.Classifier.smileRandomForest(
  500,
  6,
  1,
  0.7,
  null,
  2026
).train({
  features: training,
  classProperty: 'label',
  inputProperties: featureBands
});

print('Random Forest model:', rf);


// 8. EVALUASI

var tested = testing.classify(rf);

var confusionMatrix = tested.errorMatrix(
  'label',
  'classification',
  classValues
);

print('Confusion Matrix:', confusionMatrix);

print('Overall Accuracy:', confusionMatrix.accuracy());

print('Kappa:', confusionMatrix.kappa());

print(
  'Producer Accuracy:',
  confusionMatrix.producersAccuracy()
);

print(
  'User Accuracy:',
  confusionMatrix.consumersAccuracy()
);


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

var metricTable = ee.FeatureCollection(
  ee.List.sequence(0, 7).map(function(i) {

    i = ee.Number(i);

    return ee.Feature(null, {
      'Class ID': i,
      'Class': ee.List(classNames).get(i),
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
  'Papua Selatan 2026 Random Forest',
  true
);


// 12. LEGENDA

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
  value: 'Papua Selatan 2026 Random Forest',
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


// 13. LUAS AREA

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

var areaGroups = ee.List(areaResult.get('groups'));

var areaTable = ee.FeatureCollection(
  areaGroups.map(function(item) {

    var group = ee.Dictionary(item);

    var classId = ee.Number(group.get('class_id'));

    var areaHa = ee.Number(group.get('sum'));

    return ee.Feature(null, {
      'Class ID': classId,
      'Class': ee.List(classNames).get(classId),
      'Luas (ha)': areaHa,
      'Luas (km2)': areaHa.divide(100)
    });
  })
);

print('Luas area per kelas:', areaTable);


// 14. EXPORT TIFF

Export.image.toDrive({
  image: classified,
  description: 'PapuaSelatan_2026_RF',
  folder: 'GEE_Export',
  fileNamePrefix: 'PapuaSelatan_2026_RF',
  region: roi,
  scale: 10,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF'
});
