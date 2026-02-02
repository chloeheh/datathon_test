"""
Databusters 2026 - Section A, Question 1: When the Peg Breaks

This script analyzes:
1. When confidence begins to break down (Terra-Luna 2022 & Reserve Primary 2008)
2. How stress first becomes visible
3. How panic propagates across participants

Author: Databusters Team
Date: January 2026
"""

import zipfile
import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

class PegBreakAnalyzer:
    """Analyzes the breakdown of confidence in stablecoins and MMFs"""
    
    def __init__(self, zip_path="ERC20-stablecoins.zip"):
        """Initialize the analyzer with path to data"""
        self.zip_path = zip_path
        self.ustc_address = "0xa47c8bf37f92abed4a126bda807a7b7498661acd"
        self.wluna_address = "0xd2877702675e6ceb975b4a1dff9fb7baf4c91ea9"
        
    def load_ustc_price_data(self):
        """Load USTC price data from nested zip"""
        print("Loading USTC price data...")
        
        with zipfile.ZipFile(self.zip_path) as outer_zip:
            nested_zip = outer_zip.read("ERC20-stablecoins/price_data.zip")
            
            with zipfile.ZipFile(io.BytesIO(nested_zip)) as inner_zip:
                with inner_zip.open("price_data/ustc_price_data.csv") as f:
                    price_df = pd.read_csv(f)
        
        # Convert timestamp to datetime
        price_df['date'] = pd.to_datetime(price_df['timestamp'], unit='s', utc=True)
        price_df['date_local'] = price_df['date'].dt.tz_convert('Asia/Singapore')
        
        # Calculate price deviation from $1 peg
        price_df['peg_deviation'] = (price_df['close'] - 1.0) * 100  # percentage
        price_df['abs_deviation'] = abs(price_df['peg_deviation'])
        
        print(f"Loaded {len(price_df)} days of USTC price data")
        print(f"Date range: {price_df['date'].min()} to {price_df['date'].max()}")
        
        return price_df
    
    def load_wluna_price_data(self):
        """Load WLUNA price data"""
        print("Loading WLUNA price data...")
        
        with zipfile.ZipFile(self.zip_path) as outer_zip:
            nested_zip = outer_zip.read("ERC20-stablecoins/price_data.zip")
            
            with zipfile.ZipFile(io.BytesIO(nested_zip)) as inner_zip:
                with inner_zip.open("price_data/wluna_price_data.csv") as f:
                    wluna_df = pd.read_csv(f)
        
        wluna_df['date'] = pd.to_datetime(wluna_df['timestamp'], unit='s', utc=True)
        wluna_df['date_local'] = wluna_df['date'].dt.tz_convert('Asia/Singapore')
        
        print(f"Loaded {len(wluna_df)} days of WLUNA price data")
        
        return wluna_df
    
    def load_transaction_data(self, sample_size=None):
        """Load transaction data (can specify sample size for testing)"""
        print("Loading transaction data...")
        
        with zipfile.ZipFile(self.zip_path) as z:
            with z.open("ERC20-stablecoins/token_transfers.csv") as f:
                if sample_size:
                    df = pd.read_csv(f, nrows=sample_size)
                else:
                    # For production, load in chunks to avoid memory issues
                    df = pd.read_csv(f)
        
        # Convert timestamp
        df['datetime'] = pd.to_datetime(df['time_stamp'], unit='s', utc=True)
        df['date'] = df['datetime'].dt.date
        df['hour'] = df['datetime'].dt.hour
        
        # Convert value to numeric (handle scientific notation)
        df['value_numeric'] = pd.to_numeric(df['value'], errors='coerce')
        
        print(f"Loaded {len(df)} transactions")
        print(f"Date range: {df['datetime'].min()} to {df['datetime'].max()}")
        
        return df
    
    def load_event_data(self):
        """Load sentiment/event data"""
        print("Loading event data...")
        
        with zipfile.ZipFile(self.zip_path) as z:
            with z.open("ERC20-stablecoins/event_data.csv") as f:
                events_df = pd.read_csv(f, encoding='latin-1')
        
        events_df['date'] = pd.to_datetime(events_df['timestamp'], unit='s', utc=True)
        events_df['date_local'] = events_df['date'].dt.tz_convert('Asia/Singapore')
        
        print(f"Loaded {len(events_df)} events")
        
        return events_df
    
    def identify_peg_break_point(self, price_df, threshold=0.5):
        """
        Identify the exact moment when the peg breaks
        
        Parameters:
        - threshold: deviation percentage that constitutes "breaking" (default 0.5%)
        """
        print("\n" + "="*60)
        print("IDENTIFYING PEG BREAK POINT")
        print("="*60)
        
        # Find first significant deviation
        breaking_point = price_df[price_df['abs_deviation'] > threshold].iloc[0] if len(price_df[price_df['abs_deviation'] > threshold]) > 0 else None
        
        if breaking_point is not None:
            print(f"\n🚨 First deviation >{threshold}%: {breaking_point['date_local'].strftime('%Y-%m-%d')}")
            print(f"   Price: ${breaking_point['close']:.4f}")
            print(f"   Deviation: {breaking_point['peg_deviation']:.2f}%")
        
        # Find point of no return (>5% deviation sustained)
        critical_point = price_df[price_df['abs_deviation'] > 5].iloc[0] if len(price_df[price_df['abs_deviation'] > 5]) > 0 else None
        
        if critical_point is not None:
            print(f"\n💀 Critical threshold (>5% deviation): {critical_point['date_local'].strftime('%Y-%m-%d')}")
            print(f"   Price: ${critical_point['close']:.4f}")
            print(f"   Deviation: {critical_point['peg_deviation']:.2f}%")
        
        # Find catastrophic collapse (>50% deviation)
        collapse_point = price_df[price_df['abs_deviation'] > 50].iloc[0] if len(price_df[price_df['abs_deviation'] > 50]) > 0 else None
        
        if collapse_point is not None:
            print(f"\n☠️  Total collapse (>50% deviation): {collapse_point['date_local'].strftime('%Y-%m-%d')}")
            print(f"   Price: ${collapse_point['close']:.4f}")
            print(f"   Deviation: {collapse_point['peg_deviation']:.2f}%")
        
        return {
            'first_break': breaking_point,
            'critical': critical_point,
            'collapse': collapse_point
        }
    
    def analyze_transaction_velocity(self, tx_df, crisis_start='2022-05-01', crisis_end='2022-05-15'):
        """
        Analyze how transaction patterns change during crisis
        """
        print("\n" + "="*60)
        print("ANALYZING TRANSACTION VELOCITY")
        print("="*60)
        
        # Filter to crisis period
        crisis_start_dt = pd.to_datetime(crisis_start)
        crisis_end_dt = pd.to_datetime(crisis_end)
        
        crisis_tx = tx_df[
            (tx_df['datetime'] >= crisis_start_dt) & 
            (tx_df['datetime'] <= crisis_end_dt)
        ]
        
        # USTC transactions
        ustc_tx = crisis_tx[crisis_tx['contract_address'] == self.ustc_address].copy()
        wluna_tx = crisis_tx[crisis_tx['contract_address'] == self.wluna_address].copy()
        
        print(f"\nCrisis period: {crisis_start} to {crisis_end}")
        print(f"Total USTC transactions: {len(ustc_tx):,}")
        print(f"Total WLUNA transactions: {len(wluna_tx):,}")
        
        # Daily aggregation
        ustc_daily = ustc_tx.groupby('date').agg({
            'value_numeric': ['count', 'sum', 'mean'],
            'from_address': 'nunique',
            'to_address': 'nunique'
        }).reset_index()
        
        ustc_daily.columns = ['date', 'tx_count', 'total_value', 'avg_value', 'unique_senders', 'unique_receivers']
        
        # Calculate baseline (April 2022)
        baseline_start = pd.to_datetime('2022-04-01')
        baseline_end = pd.to_datetime('2022-04-30')
        
        baseline_tx = tx_df[
            (tx_df['datetime'] >= baseline_start) & 
            (tx_df['datetime'] <= baseline_end) &
            (tx_df['contract_address'] == self.ustc_address)
        ]
        
        baseline_daily_avg = len(baseline_tx) / 30
        
        print(f"\nBaseline (April 2022) daily average: {baseline_daily_avg:.0f} transactions/day")
        
        if len(ustc_daily) > 0:
            peak_day = ustc_daily.loc[ustc_daily['tx_count'].idxmax()]
            print(f"\nPeak activity day: {peak_day['date']}")
            print(f"  Transactions: {peak_day['tx_count']:,.0f} ({peak_day['tx_count']/baseline_daily_avg:.1f}x baseline)")
            print(f"  Unique participants: {peak_day['unique_senders'] + peak_day['unique_receivers']:,.0f}")
        
        return ustc_daily, wluna_tx
    
    def analyze_panic_propagation(self, tx_df, events_df, price_df):
        """
        Analyze how panic spreads across participants
        """
        print("\n" + "="*60)
        print("ANALYZING PANIC PROPAGATION")
        print("="*60)
        
        # Filter to May 2022 crisis
        crisis_period = tx_df[
            (tx_df['datetime'] >= '2022-05-01') & 
            (tx_df['datetime'] <= '2022-05-15')
        ]
        
        ustc_crisis = crisis_period[crisis_period['contract_address'] == self.ustc_address].copy()
        
        # Hourly aggregation to see panic speed
        ustc_crisis['date_hour'] = ustc_crisis['datetime'].dt.floor('H')
        
        hourly_panic = ustc_crisis.groupby('date_hour').agg({
            'value_numeric': 'count',
            'from_address': 'nunique',
            'to_address': 'nunique'
        }).reset_index()
        
        hourly_panic.columns = ['datetime', 'tx_count', 'unique_senders', 'unique_receivers']
        hourly_panic['total_participants'] = hourly_panic['unique_senders'] + hourly_panic['unique_receivers']
        
        # Calculate velocity (rate of change)
        hourly_panic['tx_velocity'] = hourly_panic['tx_count'].pct_change() * 100
        hourly_panic['participant_velocity'] = hourly_panic['total_participants'].pct_change() * 100
        
        print(f"\nHourly transaction data points: {len(hourly_panic)}")
        
        # Find peak panic hour
        if len(hourly_panic) > 0:
            peak_hour = hourly_panic.loc[hourly_panic['tx_count'].idxmax()]
            print(f"\nPeak panic hour: {peak_hour['datetime']}")
            print(f"  Transactions: {peak_hour['tx_count']:,.0f}")
            print(f"  Unique participants: {peak_hour['total_participants']:,.0f}")
        
        # Sentiment analysis from events
        ustc_events = events_df[events_df['stablecoin'] == 'ustc'].copy()
        print(f"\nUSTC-related events: {len(ustc_events)}")
        print(f"  Negative events: {len(ustc_events[ustc_events['type'] == 'negative'])}")
        print(f"  Positive events: {len(ustc_events[ustc_events['type'] == 'positive'])}")
        
        return hourly_panic, ustc_events
    
    def create_peg_break_visualization(self, price_df, peg_points, events_df, output_path='peg_break_timeline.png'):
        """
        Create comprehensive visualization of peg break
        """
        print("\nCreating peg break visualization...")
        
        fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
        
        # Filter to crisis period
        crisis_price = price_df[
            (price_df['date'] >= '2022-04-15') & 
            (price_df['date'] <= '2022-05-20')
        ].copy()
        
        # Plot 1: Price with peg line
        ax1 = axes[0]
        ax1.plot(crisis_price['date_local'], crisis_price['close'], 
                linewidth=2, color='#e74c3c', label='USTC Price')
        ax1.axhline(y=1.0, color='green', linestyle='--', linewidth=1.5, 
                   label='$1.00 Peg Target', alpha=0.7)
        ax1.fill_between(crisis_price['date_local'], 0.95, 1.05, 
                         alpha=0.2, color='green', label='Stability Band (±5%)')
        
        # Mark key events
        if peg_points['first_break'] is not None:
            ax1.axvline(peg_points['first_break']['date_local'], 
                       color='orange', linestyle=':', linewidth=2, alpha=0.7)
            ax1.text(peg_points['first_break']['date_local'], 1.1, 
                    'First Break', rotation=90, va='bottom', fontsize=9)
        
        if peg_points['critical'] is not None:
            ax1.axvline(peg_points['critical']['date_local'], 
                       color='red', linestyle=':', linewidth=2, alpha=0.7)
            ax1.text(peg_points['critical']['date_local'], 1.1, 
                    'Critical (>5%)', rotation=90, va='bottom', fontsize=9)
        
        if peg_points['collapse'] is not None:
            ax1.axvline(peg_points['collapse']['date_local'], 
                       color='darkred', linestyle=':', linewidth=2, alpha=0.7)
            ax1.text(peg_points['collapse']['date_local'], 1.1, 
                    'Collapse', rotation=90, va='bottom', fontsize=9)
        
        ax1.set_ylabel('Price (USD)', fontsize=12, fontweight='bold')
        ax1.set_title('Terra USTC Peg Break - Price Timeline', 
                     fontsize=14, fontweight='bold', pad=20)
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, max(1.2, crisis_price['close'].max() * 1.1))
        
        # Plot 2: Deviation percentage
        ax2 = axes[1]
        ax2.fill_between(crisis_price['date_local'], 0, crisis_price['abs_deviation'],
                        alpha=0.6, color='#c0392b', label='Absolute Deviation')
        ax2.axhline(y=0.5, color='orange', linestyle='--', linewidth=1, alpha=0.7, label='0.5% Threshold')
        ax2.axhline(y=5, color='red', linestyle='--', linewidth=1, alpha=0.7, label='5% Critical')
        ax2.set_ylabel('Deviation from Peg (%)', fontsize=12, fontweight='bold')
        ax2.set_title('Confidence Breakdown - Deviation from $1 Peg', 
                     fontsize=14, fontweight='bold', pad=20)
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Volatility (high-low range)
        ax3 = axes[2]
        crisis_price['daily_range'] = crisis_price['high'] - crisis_price['low']
        crisis_price['volatility'] = (crisis_price['daily_range'] / crisis_price['open']) * 100
        
        ax3.bar(crisis_price['date_local'], crisis_price['volatility'], 
               alpha=0.7, color='#34495e', label='Daily Volatility')
        ax3.set_ylabel('Intraday Volatility (%)', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax3.set_title('Market Stress - Intraday Price Volatility', 
                     fontsize=14, fontweight='bold', pad=20)
        ax3.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {output_path}")
        
        return fig
    
    def create_transaction_velocity_chart(self, hourly_data, output_path='transaction_velocity.png'):
        """
        Visualize panic propagation through transaction velocity
        """
        print("\nCreating transaction velocity chart...")
        
        fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
        
        # Plot 1: Transaction count over time
        ax1 = axes[0]
        ax1.fill_between(hourly_data['datetime'], 0, hourly_data['tx_count'],
                        alpha=0.6, color='#3498db', label='Transactions per Hour')
        ax1.set_ylabel('Transactions per Hour', fontsize=12, fontweight='bold')
        ax1.set_title('Panic Propagation - Transaction Volume During Terra Crisis', 
                     fontsize=14, fontweight='bold', pad=20)
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # Annotate peak
        peak_idx = hourly_data['tx_count'].idxmax()
        peak = hourly_data.loc[peak_idx]
        ax1.annotate(f"Peak: {peak['tx_count']:,.0f} tx/hr",
                    xy=(peak['datetime'], peak['tx_count']),
                    xytext=(10, 30), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        
        # Plot 2: Unique participants
        ax2 = axes[1]
        ax2.plot(hourly_data['datetime'], hourly_data['unique_senders'], 
                linewidth=2, color='#e74c3c', marker='o', markersize=3, 
                label='Unique Senders', alpha=0.7)
        ax2.plot(hourly_data['datetime'], hourly_data['unique_receivers'], 
                linewidth=2, color='#27ae60', marker='s', markersize=3,
                label='Unique Receivers', alpha=0.7)
        ax2.plot(hourly_data['datetime'], hourly_data['total_participants'], 
                linewidth=2.5, color='#8e44ad', marker='D', markersize=4,
                label='Total Participants', alpha=0.9)
        ax2.set_ylabel('Unique Participants', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Date & Time', fontsize=12, fontweight='bold')
        ax2.set_title('Network Contagion - Spread of Panic Across Users', 
                     fontsize=14, fontweight='bold', pad=20)
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {output_path}")
        
        return fig
    
    def generate_summary_statistics(self, price_df, tx_daily, peg_points):
        """
        Generate summary statistics for the report
        """
        print("\n" + "="*60)
        print("SUMMARY STATISTICS")
        print("="*60)
        
        # Calculate crisis metrics
        if peg_points['first_break'] is not None and peg_points['collapse'] is not None:
            time_to_collapse = (peg_points['collapse']['date'] - peg_points['first_break']['date']).days
            print(f"\n⏱️  Time from first break to collapse: {time_to_collapse} days")
        
        # Price metrics
        crisis_prices = price_df[
            (price_df['date'] >= '2022-05-07') & 
            (price_df['date'] <= '2022-05-12')
        ]
        
        if len(crisis_prices) > 0:
            print(f"\n💰 Price Statistics (May 7-12, 2022):")
            print(f"   Starting price: ${crisis_prices.iloc[0]['close']:.4f}")
            print(f"   Ending price: ${crisis_prices.iloc[-1]['close']:.4f}")
            print(f"   Maximum deviation: {crisis_prices['abs_deviation'].max():.2f}%")
            print(f"   Total value lost: {((1 - crisis_prices.iloc[-1]['close']) * 100):.1f}%")
        
        # Transaction metrics
        if len(tx_daily) > 0:
            print(f"\n📊 Transaction Statistics:")
            print(f"   Total transactions during crisis: {tx_daily['tx_count'].sum():,.0f}")
            print(f"   Peak daily transactions: {tx_daily['tx_count'].max():,.0f}")
            print(f"   Average daily transactions: {tx_daily['tx_count'].mean():,.0f}")
        
        return {
            'time_to_collapse_days': time_to_collapse if peg_points['first_break'] and peg_points['collapse'] else None,
            'max_deviation_pct': crisis_prices['abs_deviation'].max() if len(crisis_prices) > 0 else None,
            'total_crisis_transactions': tx_daily['tx_count'].sum() if len(tx_daily) > 0 else None
        }

def main():
    """
    Main execution function
    """
    print("="*60)
    print("DATABUSTERS 2026 - SECTION A, QUESTION 1")
    print("When the Peg Breaks: Onset and Spread")
    print("="*60)
    
    # Initialize analyzer
    analyzer = PegBreakAnalyzer()
    
    # Load data
    print("\n📥 STEP 1: Loading data...")
    ustc_price = analyzer.load_ustc_price_data()
    wluna_price = analyzer.load_wluna_price_data()
    events = analyzer.load_event_data()
    
    # For initial testing, use sample; for production, remove sample_size parameter
    transactions = analyzer.load_transaction_data(sample_size=500000)  # Remove this for full analysis
    
    # Analyze peg break
    print("\n📊 STEP 2: Identifying peg break points...")
    peg_points = analyzer.identify_peg_break_point(ustc_price, threshold=0.5)
    
    # Analyze transaction velocity
    print("\n📊 STEP 3: Analyzing transaction patterns...")
    tx_daily, wluna_tx = analyzer.analyze_transaction_velocity(transactions)
    
    # Analyze panic propagation
    print("\n📊 STEP 4: Analyzing panic propagation...")
    hourly_panic, ustc_events = analyzer.analyze_panic_propagation(
        transactions, events, ustc_price
    )
    
    # Generate visualizations
    print("\n📊 STEP 5: Creating visualizations...")
    analyzer.create_peg_break_visualization(ustc_price, peg_points, events)
    
    if len(hourly_panic) > 0:
        analyzer.create_transaction_velocity_chart(hourly_panic)
    
    # Generate summary
    print("\n📊 STEP 6: Generating summary statistics...")
    summary = analyzer.generate_summary_statistics(ustc_price, tx_daily, peg_points)
    
    print("\n" + "="*60)
    print("✅ ANALYSIS COMPLETE!")
    print("="*60)
    print("\nGenerated files:")
    print("  - peg_break_timeline.png")
    print("  - transaction_velocity.png")
    print("\nKey findings ready for your slide deck!")
    
    return {
        'price_data': ustc_price,
        'peg_points': peg_points,
        'tx_daily': tx_daily,
        'hourly_panic': hourly_panic,
        'events': ustc_events,
        'summary': summary
    }

if __name__ == "__main__":
    results = main()
