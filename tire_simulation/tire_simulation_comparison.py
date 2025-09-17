import fastf1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

from tire_deep_learning_module import TireDeepLearningPredictor

plt.rcParams['font.family'] = 'DejaVu Sans'
fastf1.Cache.enable_cache('Cache')

class TireSimulationComparison:
    def __init__(self):
        self.real_data = None
        self.deep_learning_predictions = None
        self.session = None
        self.deep_learning_module = TireDeepLearningPredictor()

    def load_real_f1_data(self):
        """Load real F1 data and store session for deep learning"""
        print("🏎️ Loading Real F1 2024 Bahrain GP Data...")
        self.session = fastf1.get_session(2024, 'Bahrain', 'R')
        self.session.load()

        laps = self.session.laps

        # Clean and prepare data
        real_data = laps[['Driver', 'LapNumber', 'LapTime', 'Compound', 'TyreLife']].copy()
        real_data = real_data.dropna()
        real_data['LapTime_seconds'] = real_data['LapTime'].dt.total_seconds()
        real_data = real_data[real_data['LapTime_seconds'] > 60]  # Filter unrealistic times

        self.real_data = real_data
        print(f"✅ Real data loaded: {len(real_data)} laps")
        return real_data

    def run_deep_learning_predictions(self):
        """Run deep learning telemetry-based predictions"""
        print("🤖 Running Deep Learning Predictions...")

        if self.real_data is None or self.session is None:
            raise ValueError("Real data and session not loaded")

        # Run deep learning prediction pipeline
        best_result = self.deep_learning_module.run_prediction_pipeline(self.session, self.session.laps)

        if best_result is None:
            print("❌ Deep learning prediction failed")
            return None

        # Create prediction dataframe
        self.deep_learning_predictions = self.deep_learning_module.create_prediction_dataframe(best_result)

        print(f"✅ Deep Learning predictions complete: {len(self.deep_learning_predictions)} predictions")
        return best_result

    def create_comparison_visualizations(self):
        """Create Real vs Deep Learning comparison charts"""
        print("📊 Creating Real vs Deep Learning Comparison Visualizations...")

        if self.deep_learning_predictions is None:
            print("❌ No deep learning predictions available")
            return None

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Tire Performance: Real F1 Data vs Deep Learning Predictions', fontsize=16, fontweight='bold')

        # 1. Lap Time Distribution Histogram
        ax1 = axes[0, 0]
        ax1.hist(self.real_data['LapTime_seconds'], bins=30, alpha=0.7, label='Real Data', color='blue', density=True)
        ax1.hist(self.deep_learning_predictions['LapTime_seconds'], bins=30, alpha=0.7, label='Deep Learning', color='red', density=True)
        ax1.set_xlabel('Lap Time (seconds)')
        ax1.set_ylabel('Density')
        ax1.set_title('1. Lap Time Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Compound Box Plot
        ax2 = axes[0, 1]
        compound_data = []
        labels = []

        available_compounds = set(self.real_data['Compound'].unique()) & set(self.deep_learning_predictions['Compound'].unique())

        for compound in sorted(available_compounds):
            real_times = self.real_data[self.real_data['Compound'] == compound]['LapTime_seconds']
            dl_times = self.deep_learning_predictions[self.deep_learning_predictions['Compound'] == compound]['LapTime_seconds']

            if len(real_times) > 0 and len(dl_times) > 0:
                compound_data.extend([real_times, dl_times])
                labels.extend([f'{compound}\nReal', f'{compound}\nDL'])

        if compound_data:
            ax2.boxplot(compound_data, labels=labels)
            ax2.set_ylabel('Lap Time (seconds)')
            ax2.set_title('2. Compound Performance Comparison')
            ax2.tick_params(axis='x', rotation=45)
            ax2.grid(True, alpha=0.3)

        # 3. Tire Age Scatter Plot
        ax3 = axes[0, 2]
        ax3.scatter(self.real_data['TyreLife'], self.real_data['LapTime_seconds'],
                   alpha=0.6, label='Real Data', color='blue', s=20)
        ax3.scatter(self.deep_learning_predictions['TyreLife'], self.deep_learning_predictions['LapTime_seconds'],
                   alpha=0.6, label='Deep Learning', color='red', s=20)
        ax3.set_xlabel('Tire Life (laps)')
        ax3.set_ylabel('Lap Time (seconds)')
        ax3.set_title('3. Tire Age vs Performance')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Prediction Accuracy Scatter Plot
        ax4 = axes[1, 0]

        # Match real data with predictions by creating overlapping sample
        min_len = min(len(self.real_data), len(self.deep_learning_predictions))
        real_sample = self.real_data['LapTime_seconds'].iloc[:min_len]
        pred_sample = self.deep_learning_predictions['LapTime_seconds'].iloc[:min_len]

        ax4.scatter(real_sample, pred_sample, alpha=0.6, color='purple', s=30)

        # Perfect prediction line
        min_val = min(real_sample.min(), pred_sample.min())
        max_val = max(real_sample.max(), pred_sample.max())
        ax4.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.7, label='Perfect Prediction')

        ax4.set_xlabel('Real Lap Time (s)')
        ax4.set_ylabel('Predicted Lap Time (s)')
        ax4.set_title('4. Prediction Accuracy')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # 5. Statistical Comparison
        ax5 = axes[1, 1]

        # Statistical metrics comparison
        real_stats = self.real_data['LapTime_seconds'].describe()
        dl_stats = self.deep_learning_predictions['LapTime_seconds'].describe()

        metrics = ['mean', 'std', 'min', 'max']
        x_pos = np.arange(len(metrics))
        width = 0.35

        ax5.bar(x_pos - width/2, [real_stats[m] for m in metrics], width, label='Real Data', alpha=0.8, color='blue')
        ax5.bar(x_pos + width/2, [dl_stats[m] for m in metrics], width, label='Deep Learning', alpha=0.8, color='red')

        ax5.set_xlabel('Statistical Metrics')
        ax5.set_ylabel('Lap Time (seconds)')
        ax5.set_title('5. Statistical Comparison')
        ax5.set_xticks(x_pos)
        ax5.set_xticklabels(metrics)
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # 6. Model Performance Summary
        ax6 = axes[1, 2]

        # Get model metrics from deep learning module
        if hasattr(self.deep_learning_module, 'predictions') and self.deep_learning_module.predictions:
            models = list(self.deep_learning_module.predictions.keys())
            r2_scores = [self.deep_learning_module.predictions[model]['metrics']['R²'] for model in models]
            rmse_scores = [self.deep_learning_module.predictions[model]['metrics']['RMSE'] for model in models]

            x_pos = np.arange(len(models))
            ax6_twin = ax6.twinx()

            bars1 = ax6.bar(x_pos - 0.2, r2_scores, 0.4, label='R² Score', color='green', alpha=0.7)
            bars2 = ax6_twin.bar(x_pos + 0.2, rmse_scores, 0.4, label='RMSE (s)', color='orange', alpha=0.7)

            ax6.set_xlabel('Models')
            ax6.set_ylabel('R² Score', color='green')
            ax6_twin.set_ylabel('RMSE (seconds)', color='orange')
            ax6.set_title('6. Model Performance Comparison')
            ax6.set_xticks(x_pos)
            ax6.set_xticklabels(models, rotation=45)
            ax6.set_ylim(0, 1)

            # Add value labels
            for bar, score in zip(bars1, r2_scores):
                ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{score:.3f}', ha='center', va='bottom', fontsize=8)
        else:
            ax6.text(0.5, 0.5, 'Model metrics\nnot available', ha='center', va='center', transform=ax6.transAxes)
            ax6.set_title('6. Model Performance')

        plt.tight_layout()
        plt.show()

        return fig

    def generate_comparison_report(self):
        """Generate Real vs Deep Learning comparison report"""
        print("\n" + "="*80)
        print("📋 REAL F1 DATA vs DEEP LEARNING COMPARISON REPORT")
        print("="*80)

        if self.deep_learning_predictions is None:
            print("❌ No deep learning predictions available for comparison")
            return None

        # Basic statistics
        print("\n📊 BASIC STATISTICS:")
        print("-" * 40)

        datasets = {
            'Real F1 Data': self.real_data,
            'Deep Learning Predictions': self.deep_learning_predictions
        }

        for name, data in datasets.items():
            print(f"\n{name}:")
            print(f"  Sample Size: {len(data):,}")
            print(f"  Mean Lap Time: {data['LapTime_seconds'].mean():.2f}s")
            print(f"  Std Deviation: {data['LapTime_seconds'].std():.2f}s")
            print(f"  Min Lap Time: {data['LapTime_seconds'].min():.2f}s")
            print(f"  Max Lap Time: {data['LapTime_seconds'].max():.2f}s")

        # Compound analysis
        print("\n🛞 COMPOUND ANALYSIS:")
        print("-" * 40)

        available_compounds = set(self.real_data['Compound'].unique()) & set(self.deep_learning_predictions['Compound'].unique())

        for compound in sorted(available_compounds):
            print(f"\n{compound} Compound Average Times:")
            for name, data in datasets.items():
                compound_data = data[data['Compound'] == compound]
                if len(compound_data) > 0:
                    avg_time = compound_data['LapTime_seconds'].mean()
                    print(f"  {name}: {avg_time:.2f}s")

        # Tire degradation analysis
        print("\n⏱️ TIRE DEGRADATION ANALYSIS:")
        print("-" * 40)

        for name, data in datasets.items():
            correlation = data['TyreLife'].corr(data['LapTime_seconds'])
            print(f"{name} - Tire Age vs Lap Time Correlation: {correlation:.3f}")

        # Deep Learning Model Performance
        print("\n🤖 DEEP LEARNING MODEL PERFORMANCE:")
        print("-" * 40)

        if hasattr(self.deep_learning_module, 'predictions') and self.deep_learning_module.predictions:
            for model_name, metrics in self.deep_learning_module.predictions.items():
                print(f"\n{model_name} Model:")
                print(f"  R² Score: {metrics['metrics']['R²']:.3f}")
                print(f"  RMSE: {metrics['metrics']['RMSE']:.3f} seconds")
                print(f"  MAE: {metrics['metrics']['MAE']:.3f} seconds")

        return datasets

    def run_full_comparison(self):
        """Run complete Real vs Deep Learning comparison analysis"""
        print("🚀 Starting Real F1 Data vs Deep Learning Comparison Analysis")
        print("="*60)

        # Load real F1 data
        self.load_real_f1_data()

        # Run deep learning predictions
        self.run_deep_learning_predictions()

        # Create visualizations
        self.create_comparison_visualizations()

        # Generate report
        self.generate_comparison_report()

        print("\n✅ Analysis Complete!")

        return {
            'real_data': self.real_data,
            'deep_learning_predictions': self.deep_learning_predictions,
            'deep_learning_module': self.deep_learning_module
        }

def main():
    """Main execution function"""
    comparison = TireSimulationComparison()
    results = comparison.run_full_comparison()
    return comparison, results

if __name__ == "__main__":
    comparison, results = main()