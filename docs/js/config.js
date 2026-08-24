/* ── Chart / data constants ───────────────────────────────────────────────── */
const CSV_URL = 'https://raw.githubusercontent.com/WillianMR/blockchain-performance-ml/main/data/ml_results_final.csv';

const ALG_ORDER = ['ExtraTrees','RandomForest','LightGBM','CatBoost','XGBoost','MLP','SVR','KNN','ElasticNet','Ridge','LinearRegression'];

const ALG_LABEL = {
  LinearRegression:'Regressão Linear', Ridge:'Ridge', ElasticNet:'ElasticNet',
  KNN:'KNN', SVR:'SVR', RandomForest:'Floresta Aleatória', ExtraTrees:'Floresta Extremamente Aleatória',
  XGBoost:'XGBoost', LightGBM:'LightGBM', CatBoost:'CatBoost', MLP:'MLP'
};

const ALG_FAMILY = {
  LinearRegression:'Linear', Ridge:'Linear', ElasticNet:'Linear',
  KNN:'Instância', SVR:'Kernel',
  RandomForest:'Ensemble', ExtraTrees:'Ensemble', XGBoost:'Ensemble',
  LightGBM:'Ensemble', CatBoost:'Ensemble', MLP:'Neural'
};

const FAMILY_COLOR = { Linear:'#94a3b8', Instância:'#f59e0b', Kernel:'#8b5cf6', Ensemble:'#2563eb', Neural:'#059669' };

const FAMILY_ALGS = {
  Linear:   ['LinearRegression','Ridge','ElasticNet'],
  Instância:['KNN'],
  Kernel:   ['SVR'],
  Ensemble: ['RandomForest','ExtraTrees','XGBoost','LightGBM','CatBoost'],
  Neural:   ['MLP']
};

const ALG_COLORS = {
  ExtraTrees:'#1d4ed8', RandomForest:'#2563eb', LightGBM:'#3b82f6',
  CatBoost:'#60a5fa', XGBoost:'#93c5fd',
  MLP:'#059669', SVR:'#8b5cf6', KNN:'#f59e0b',
  ElasticNet:'#94a3b8', Ridge:'#64748b', LinearRegression:'#475569'
};

const METRIC_COLOR = {
  'Total Blocos':'#2563eb', 'Throughput':'#059669', 'Total Tx':'#8b5cf6',
  'Tx/Bloco':'#f59e0b', 'Stale Rate':'#ef4444', 'Uncle Rate':'#ec4899'
};

const BTC_METRICS    = ['Total Blocos','Throughput','Total Tx','Tx/Bloco','Stale Rate'];
const ETH_METRICS    = ['Total Blocos','Throughput','Total Tx','Tx/Bloco','Stale Rate','Uncle Rate'];
const SHARED_METRICS = ['Total Blocos','Throughput','Total Tx','Tx/Bloco','Stale Rate'];

const CHART_CAPS = {
  bar:     'R² médio (holdout 30%, k=5 CV) por algoritmo. Barras de erro = ±1 DP entre folds do holdout.',
  scatter: 'Cada ponto = um algoritmo em uma métrica. Ideal: canto superior esquerdo (R² alto, MAPE baixo). Métricas com distribuição zero-inflacionada (Stale Rate e Uncle Rate) omitidas do eixo MAPE por indefinição do indicador.',
  radar:   'Perfil de desempenho por família ou algoritmos individuais. Maior área = melhor cobertura.',
  compare: 'Comparativo direto Bitcoin × Ethereum para a mesma métrica e todos os algoritmos.',
  family:  'R² médio por família de algoritmos em cada métrica. Stale Rate (BTC e ETH) e Uncle Rate (ETH) excluídos — MAPE não aplicável a distribuições zero-inflacionadas.',
  mape:    'Ranking por MAPE (%) — menor é melhor. Stale Rate (BTC/ETH) e Uncle Rate (ETH) excluídos: MAPE é indefinido ou instável quando a maioria dos valores verdadeiros é zero.'
};

const BEST = {
  Bitcoin: {
    'Tx/Bloco':     { alg:'Floresta Extremamente Aleatória', r2:'1,0000', cls:'r2-perfect' },
    'Total Blocos': { alg:'Floresta Extremamente Aleatória', r2:'0,9851', cls:'r2-high' },
    'Throughput':   { alg:'Floresta Aleatória',              r2:'0,9691', cls:'r2-high' },
    'Total Tx':     { alg:'CatBoost',                        r2:'0,9730', cls:'r2-high' },
    'Stale Rate':   { alg:'CatBoost',                        r2:'0,1067', cls:'r2-low' }
  },
  Ethereum: {
    'Total Blocos': { alg:'CatBoost',           r2:'0,9996', cls:'r2-perfect' },
    'Throughput':   { alg:'CatBoost',           r2:'0,9958', cls:'r2-perfect' },
    'Total Tx':     { alg:'CatBoost',           r2:'0,9972', cls:'r2-perfect' },
    'Tx/Bloco':     { alg:'Floresta Aleatória', r2:'0,9932', cls:'r2-perfect' },
    'Stale Rate':   { alg:'CatBoost',           r2:'0,9777', cls:'r2-high' },
    'Uncle Rate':   { alg:'CatBoost',           r2:'0,9782', cls:'r2-high' }
  }
};
