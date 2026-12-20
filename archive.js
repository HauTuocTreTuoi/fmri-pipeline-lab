/* Historic, paired, fixed-regional-input experiments. No individual records. */
const STUDY = {
  40: {
    name: "40 subjects", short: "40-subject cohort", cases: 20, frames: 7104,
    design: "One fixed stratified 5-fold split", repeats: 1,
    all: [57.5, 57.5], selected: [87.5, 87.5], pde: [50, 42.5], loo: [37.5, 7.5],
    flips: 19, winOnly: 11, colabOnly: 8, affected: 19, rho: .949519, spatial: [37, 36],
    validation: [87.5, 72.5], validationNote: "One Windows split with 40 regional time series.",
    blas: [57.5, 50],
    checkpoints: [["Paper coefficients", 75, 72.5], ["Fixed paper embedding", 75, 72.5],
                  ["Refit from paper signals", 52.5, 50], ["Windows regional run", 50, 37.5],
                  ["Colab regional run", 42.5, 7.5]]
  },
  226: {
    name: "NYU · 226 subjects", short: "NYU cohort", cases: 123, frames: 39735,
    design: "200 shuffled stratified 5-fold splits", repeats: 200,
    all: [57.11845, 57.11845], selected: [72.201884, 72.201884],
    pde: [51.93874396, 52.12342995], loo: [54.42478, 47.3451],
    flips: 8236, winOnly: 4076, colabOnly: 4160, affected: 189, rho: .977, spatial: [214, 215],
    validation: [72.17, 54.34], validationNote: "Ten paired NYU splits. The majority-class baseline is 54.42%.",
    blas: [51.94, 57.99]
  }
};
const STEPS = [
 ["Choose a cohort","Which observations enter the model?",
  "Each participant contributes a sequence of brain volumes and a binary study label. The smaller cohort has equal class counts. NYU has more ADHD records than controls.",
  "Start from preprocessed scans to estimate spatial maps, or use local regional signals to hold these maps fixed. Saved features skip directly to validation."],
 ["Extract signals","How do scans become a time series?",
  "CanICA estimates twenty spatial components across scans. Projecting each scan onto these maps gives one column per component and one row per time point.",
  "A shared decomposition can change the signals for many participants at once. Hold the regional input fixed to isolate later stages."],
 ["Build connectivity","How do the regions vary together?",
  "The connectivity branch estimates a 20 × 20 correlation matrix for each participant. Vectorizing one triangle with the diagonal produces 210 values.",
  "All connections enter one baseline. A second model keeps only connections selected by a ridge classifier. Selecting from the entire cohort uses held-out labels."],
 ["Filter and embed","Where do the numerical paths diverge?",
  "The PDE branch filters each signal in the frequency domain, then UMAP places time points in two dimensions. A second filter smooths each participant’s trajectory.",
  "The 40-subject workflow transforms each sequence after fitting. NYU splits a joint embedding. A high distance correlation can still hide local changes."],
 ["Fit a surface","What does XGBoost estimate?",
  "For each participant, boosted trees predict the second embedding coordinate from the first coordinate and the frame number. Evaluating the model on a grid gives a surface u(x,t).",
  "Small coordinate changes can alter tree splits. The surface describes the embedded sequence. Its axes do not represent anatomical locations."],
 ["Estimate the PDE","Which terms explain changes over time?",
  "Regress the time derivative on a constant, u, its first and second spatial derivatives and their products with u. A sparse fit can drop a term entirely.",
  "The two-term classifier uses uₓₓ and u·uₓₓ. Inspect the six coefficients for zero terms before attributing changes in accuracy to the classifier."],
 ["Validate predictions","How stable is the result?",
  "A support vector classifier predicts the held-out fold. Each repeat uses the same folds for all branches. Accuracy averages the fold percentages. Balanced accuracy averages the two class recalls.",
  "Repeat the split to measure sensitivity. Move feature selection inside training folds to reduce leakage. The shared maps and embedding still use cohort-wide information."]
];
