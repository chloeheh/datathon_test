"""
Databusters 2026 - Section A, Question 1: When the Peg Breaks

Analysis of Terra-Luna stablecoin run (May 2022) examining:
- Timing of confidence breakdown
- Transaction velocity during crisis
- Panic propagation patterns

This script is designed to be reproducible and uses the full dataset.

Authors: [Your Team Name]
Date: February 2026
Dataset: ERC20-stablecoins (Terra-Luna on-chain data)
"""

import zipfile
import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set visualization parameters
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'sans-serif'

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Contract addresses for Terra ecosystem tokens
USTC_ADDRESS = "0xa47c8bf37f92abed4a126bda807a7b7498661acd"  # TerraUSD Classic
WLUNA_ADDRESS = "0xd2877702675e6ceb975b4a1dff9fb7baf4c91ea9"  # Wrapped LUNA

# Analysis period for crisis
CRISIS_START = '2022-05-01'
CRISIS_END = '2022-05-15'

# Baseline period for comparison
BASELINE_START = '2022-04-01'
BASELINE_END = '2022-04-30'

# Peg deviation thresholds
THRESHOLD_WARNING = 0.5   # 0.5% deviation
THRESHOLD_CRITICAL = 5.0  # 5% deviation
THRESHOLD_COLLAPSE = 50.0 # 50% deviation

print("=" * 80)
print("DATABUSTERS 2026 - SECTION A, QUESTION 1")
print("When the Peg Breaks: Onset and Spread of Financial Runs")
print("=" * 80)
print()

# ==============================================================================
# DATA LOADING
# ==============================================================================

print("STEP 1: Loading Data")
print("-" * 80)

# Validate data directory exists
if not os.path.exists("ERC20-stablecoins"):
    raise FileNotFoundError(
        "ERC20-stablecoins directory not found. "
        "Please extract ERC20-stablecoins.zip to the current directory."
    )

# Load USTC price data
print("Loading USTC price data from price_data.zip...")
try:
    with zipfile.ZipFile("ERC20-stablecoins/price_data.zip") as price_zip:
        with price_zip.open("price_data/ustc_price_data.csv") as f:
            ustc_price = pd.read_csv(f)
    
    # Convert Unix timestamp to datetime
    ustc_price['date'] = pd.to_datetime(ustc_price['timestamp'], unit='s', utc=True)
    ustc_price['date_local'] = ustc_price['date'].dt.tz_convert('Asia/Singapore')
    
    # Calculate deviation metrics
    ustc_price['peg_deviation'] = (ustc_price['close'] - 1.0) * 100
    ustc_price['abs_deviation'] = abs(ustc_price['peg_deviation'])
    
    print(f"Successfully loaded {len(ustc_price)} days of USTC price data")
    print(f"Date range: {ustc_price['date'].min().date()} to {ustc_price['date'].max().date()}")
    
except Exception as e:
    raise RuntimeError(f"Failed to load USTC price data: {e}")

# Load WLUNA price data
print("\nLoading WLUNA price data...")
try:
    with zipfile.ZipFile("ERC20-stablecoins/price_data.zip") as price_zip:
        with price_zip.open("price_data/wluna_price_data.csv") as f:
            wluna_price = pd.read_csv(f)
    
    wluna_price['date'] = pd.to_datetime(wluna_price['timestamp'], unit='s', utc=True)
    wluna_price['date_local'] = wluna_price['date'].dt.tz_convert('Asia/Singapore')
    
    print(f"Successfully loaded {len(wluna_price)} days of WLUNA price data")
    
except Exception as e:
    print(f"Warning: Could not load WLUNA price data: {e}")
    wluna_price = pd.DataFrame()

# Load transaction data - FULL DATASET
print("\nLoading transaction data (full dataset)...")
print("Note: This may take 2-5 minutes depending on system performance...")

try:
    # Load complete transaction dataset
    transactions = pd.read_csv("ERC20-stablecoins/token_transfers.csv")
    
    # Process timestamps
    transactions['datetime'] = pd.to_datetime(transactions['time_stamp'], unit='s', utc=True)
    transactions['date'] = transactions['datetime'].dt.date
    transactions['hour'] = transactions['datetime'].dt.hour
    
    # Convert value to numeric, handling potential formatting issues
    transactions['value_numeric'] = pd.to_numeric(transactions['value'], errors='coerce')
    
    print(f"Successfully loaded {len(transactions):,} transactions")
    print(f"Date range: {transactions['datetime'].min().date()} to {transactions['datetime'].max().date()}")
    print(f"Unique contracts: {transactions['contract_address'].nunique()}")
    print(f"Memory usage: {transactions.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    
except Exception as e:
    raise RuntimeError(f"Failed to load transaction data: {e}")

# Load event/sentiment data
print("\nLoading event data...")
try:
    events = pd.read_csv("ERC20-stablecoins/event_data.csv", encoding='latin-1')
    events['date'] = pd.to_datetime(events['timestamp'], unit='s', utc=True)
    events['date_local'] = events['date'].dt.tz_convert('Asia/Singapore')
    
    # Filter to USTC-related events
    ustc_events = events[events['stablecoin'] == 'ustc'].copy()
    
    print(f"Successfully loaded {len(events)} events")
    print(f"USTC-related events: {len(ustc_events)}")
    print(f"Positive events: {len(ustc_events[ustc_events['type'] == 'positive'])}")
    print(f"Negative events: {len(ustc_events[ustc_events['type'] == 'negative'])}")
    
except Exception as e:
    print(f"Warning: Could not load event data: {e}")
    events = pd.DataFrame()
    ustc_events = pd.DataFrame()

print()

# ==============================================================================
# ANALYSIS: IDENTIFYING PEG BREAK POINTS
# ==============================================================================

print("STEP 2: Identifying Peg Break Points")
print("-" * 80)

# Find first significant deviation
first_break_df = ustc_price[ustc_price['abs_deviation'] > THRESHOLD_WARNING]
if len(first_break_df) > 0:
    first_break = first_break_df.iloc[0]
    print(f"\nFirst deviation >{THRESHOLD_WARNING}%:")
    print(f"  Date: {first_break['date_local'].strftime('%Y-%m-%d %H:%M %Z')}")
    print(f"  Price: ${first_break['close']:.6f}")
    print(f"  Deviation: {first_break['peg_deviation']:.4f}%")
else:
    first_break = None
    print(f"\nNo deviation >{THRESHOLD_WARNING}% detected in dataset")

# Find critical threshold
critical_df = ustc_price[ustc_price['abs_deviation'] > THRESHOLD_CRITICAL]
if len(critical_df) > 0:
    critical = critical_df.iloc[0]
    print(f"\nCritical threshold (>{THRESHOLD_CRITICAL}%):")
    print(f"  Date: {critical['date_local'].strftime('%Y-%m-%d %H:%M %Z')}")
    print(f"  Price: ${critical['close']:.6f}")
    print(f"  Deviation: {critical['peg_deviation']:.4f}%")
else:
    critical = None
    print(f"\nNo critical deviation >{THRESHOLD_CRITICAL}% detected")

# Find total collapse
collapse_df = ustc_price[ustc_price['abs_deviation'] > THRESHOLD_COLLAPSE]
if len(collapse_df) > 0:
    collapse = collapse_df.iloc[0]
    print(f"\nTotal collapse (>{THRESHOLD_COLLAPSE}%):")
    print(f"  Date: {collapse['date_local'].strftime('%Y-%m-%d %H:%M %Z')}")
    print(f"  Price: ${collapse['close']:.6f}")
    print(f"  Deviation: {collapse['peg_deviation']:.4f}%")
else:
    collapse = None
    print(f"\nNo collapse >{THRESHOLD_COLLAPSE}% detected")

# Calculate time to collapse
if first_break is not None and collapse is not None:
    time_delta = collapse['date'] - first_break['date']
    days_to_collapse = time_delta.days
    hours_to_collapse = time_delta.total_seconds() / 3600
    
    print(f"\nTime from first break to collapse:")
    print(f"  Days: {days_to_collapse}")
    print(f"  Hours: {hours_to_collapse:.1f}")
    print(f"  Average collapse rate: {THRESHOLD_COLLAPSE / hours_to_collapse:.2f}% per hour")

# Crisis period statistics
crisis_price = ustc_price[
    (ustc_price['date'] >= CRISIS_START) & 
    (ustc_price['date'] <= CRISIS_END)
].copy()

if len(crisis_price) > 0:
    print(f"\nCrisis period price statistics ({CRISIS_START} to {CRISIS_END}):")
    print(f"  Starting price: ${crisis_price.iloc[0]['close']:.6f}")
    print(f"  Ending price: ${crisis_price.iloc[-1]['close']:.6f}")
    print(f"  Minimum price: ${crisis_price['close'].min():.6f}")
    print(f"  Maximum price: ${crisis_price['close'].max():.6f}")
    print(f"  Maximum deviation: {crisis_price['abs_deviation'].max():.4f}%")
    print(f"  Total value lost: {((1 - crisis_price.iloc[-1]['close']) / 1.0 * 100):.2f}%")
    print(f"  Standard deviation: ${crisis_price['close'].std():.6f}")

print()

# ==============================================================================
# ANALYSIS: TRANSACTION VELOCITY AND PANIC PROPAGATION
# ==============================================================================

print("STEP 3: Analyzing Transaction Velocity and Panic Propagation")
print("-" * 80)

# Filter transactions to crisis period
crisis_transactions = transactions[
    (transactions['datetime'] >= CRISIS_START) & 
    (transactions['datetime'] <= CRISIS_END)
].copy()

# Filter to USTC transactions
ustc_crisis_tx = crisis_transactions[
    crisis_transactions['contract_address'] == USTC_ADDRESS
].copy()

print(f"\nCrisis period transaction counts:")
print(f"  Total transactions (all tokens): {len(crisis_transactions):,}")
print(f"  USTC transactions: {len(ustc_crisis_tx):,}")
print(f"  USTC percentage of total: {len(ustc_crisis_tx) / len(crisis_transactions) * 100:.2f}%")

# Daily aggregation
if len(ustc_crisis_tx) > 0:
    daily_stats = ustc_crisis_tx.groupby(
        ustc_crisis_tx['datetime'].dt.date
    ).agg({
        'value_numeric': ['count', 'sum', 'mean', 'median'],
        'from_address': 'nunique',
        'to_address': 'nunique'
    }).reset_index()
    
    daily_stats.columns = [
        'date', 'tx_count', 'total_value', 'mean_value', 'median_value',
        'unique_senders', 'unique_receivers'
    ]
    daily_stats['total_participants'] = (
        daily_stats['unique_senders'] + daily_stats['unique_receivers']
    )
    
    # Find peak activity day
    peak_day = daily_stats.loc[daily_stats['tx_count'].idxmax()]
    
    print(f"\nDaily statistics:")
    print(f"  Peak activity date: {peak_day['date']}")
    print(f"  Peak transactions: {peak_day['tx_count']:,.0f}")
    print(f"  Peak unique senders: {peak_day['unique_senders']:,.0f}")
    print(f"  Peak unique receivers: {peak_day['unique_receivers']:,.0f}")
    print(f"  Peak total participants: {peak_day['total_participants']:,.0f}")
    
    # Hourly aggregation for detailed velocity analysis
    print("\nCalculating hourly transaction velocity...")
    
    ustc_crisis_indexed = ustc_crisis_tx.set_index('datetime')
    
    hourly_stats = ustc_crisis_indexed.groupby(
        pd.Grouper(freq='1h')
    ).agg({
        'value_numeric': ['count', 'sum', 'mean'],
        'from_address': 'nunique',
        'to_address': 'nunique'
    }).reset_index()
    
    hourly_stats.columns = [
        'datetime', 'tx_count', 'total_value', 'mean_value',
        'unique_senders', 'unique_receivers'
    ]
    
    # Remove hours with no activity
    hourly_stats = hourly_stats[hourly_stats['tx_count'] > 0].copy()
    hourly_stats['total_participants'] = (
        hourly_stats['unique_senders'] + hourly_stats['unique_receivers']
    )
    
    # Calculate velocity metrics
    hourly_stats['tx_velocity'] = hourly_stats['tx_count'].pct_change() * 100
    hourly_stats['participant_velocity'] = (
        hourly_stats['total_participants'].pct_change() * 100
    )
    
    # Find peak hour
    if len(hourly_stats) > 0:
        peak_hour = hourly_stats.loc[hourly_stats['tx_count'].idxmax()]
        
        print(f"\nHourly statistics:")
        print(f"  Peak activity hour: {peak_hour['datetime']}")
        print(f"  Peak transactions per hour: {peak_hour['tx_count']:,.0f}")
        print(f"  Peak unique senders: {peak_hour['unique_senders']:,.0f}")
        print(f"  Peak unique receivers: {peak_hour['unique_receivers']:,.0f}")
        print(f"  Peak total participants: {peak_hour['total_participants']:,.0f}")
        
        # Calculate average velocity during peak period
        peak_period = hourly_stats.nlargest(10, 'tx_count')
        print(f"\nTop 10 hours statistics:")
        print(f"  Average transactions: {peak_period['tx_count'].mean():,.0f}")
        print(f"  Average participants: {peak_period['total_participants'].mean():,.0f}")

# Baseline comparison
baseline_transactions = transactions[
    (transactions['datetime'] >= BASELINE_START) & 
    (transactions['datetime'] <= BASELINE_END) &
    (transactions['contract_address'] == USTC_ADDRESS)
].copy()

if len(baseline_transactions) > 0:
    baseline_days = (pd.to_datetime(BASELINE_END) - pd.to_datetime(BASELINE_START)).days
    baseline_daily_avg = len(baseline_transactions) / baseline_days
    
    print(f"\nBaseline comparison (April 2022):")
    print(f"  Baseline daily average: {baseline_daily_avg:,.0f} transactions")
    print(f"  Crisis peak day: {peak_day['tx_count']:,.0f} transactions")
    print(f"  Increase factor: {peak_day['tx_count'] / baseline_daily_avg:.2f}x")
    print(f"  Baseline total: {len(baseline_transactions):,} transactions")
    print(f"  Crisis total: {len(ustc_crisis_tx):,} transactions")

print()

# ==============================================================================
# VISUALIZATION 1: PEG BREAK TIMELINE
# ==============================================================================

print("STEP 4: Generating Visualizations")
print("-" * 80)
print("\nCreating Visualization 1: Peg Break Timeline...")

fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

# Filter price data to visualization period
viz_price = ustc_price[
    (ustc_price['date'] >= '2022-04-15') & 
    (ustc_price['date'] <= '2022-05-20')
].copy()

# Panel 1: Price trajectory
ax1 = axes[0]
ax1.plot(
    viz_price['date_local'], 
    viz_price['close'],
    linewidth=2.5, 
    color='#e74c3c', 
    label='USTC Price',
    marker='o', 
    markersize=4
)
ax1.axhline(
    y=1.0, 
    color='#27ae60', 
    linestyle='--', 
    linewidth=2,
    label='$1.00 Peg Target', 
    alpha=0.8
)
ax1.fill_between(
    viz_price['date_local'], 
    0.95, 
    1.05,
    alpha=0.15, 
    color='#27ae60', 
    label='±5% Stability Band'
)

# Mark critical events
if first_break is not None:
    ax1.axvline(
        first_break['date_local'],
        color='#f39c12',
        linestyle=':',
        linewidth=2,
        alpha=0.7,
        label='First Break'
    )
    
if critical is not None:
    ax1.axvline(
        critical['date_local'],
        color='#e67e22',
        linestyle=':',
        linewidth=2,
        alpha=0.7,
        label='Critical Threshold'
    )
    
if collapse is not None:
    ax1.axvline(
        collapse['date_local'],
        color='#c0392b',
        linestyle=':',
        linewidth=2,
        alpha=0.7,
        label='Collapse'
    )

ax1.set_ylabel('Price (USD)', fontsize=12, fontweight='bold')
ax1.set_title(
    'Terra USTC Price Trajectory - May 2022 Crisis',
    fontsize=14,
    fontweight='bold',
    pad=20
)
ax1.legend(loc='upper right', fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.set_ylim(bottom=0, top=max(1.2, viz_price['close'].max() * 1.1))

# Panel 2: Deviation from peg
ax2 = axes[1]
colors = [
    '#27ae60' if x < THRESHOLD_WARNING 
    else '#f39c12' if x < THRESHOLD_CRITICAL 
    else '#c0392b' 
    for x in viz_price['abs_deviation']
]
ax2.bar(
    viz_price['date_local'],
    viz_price['abs_deviation'],
    alpha=0.7,
    color=colors,
    width=0.8
)
ax2.axhline(
    y=THRESHOLD_WARNING,
    color='#f39c12',
    linestyle='--',
    linewidth=1.5,
    alpha=0.7,
    label=f'{THRESHOLD_WARNING}% Warning'
)
ax2.axhline(
    y=THRESHOLD_CRITICAL,
    color='#e74c3c',
    linestyle='--',
    linewidth=1.5,
    alpha=0.7,
    label=f'{THRESHOLD_CRITICAL}% Critical'
)
ax2.set_ylabel('Absolute Deviation (%)', fontsize=12, fontweight='bold')
ax2.set_title(
    'Peg Deviation Severity',
    fontsize=14,
    fontweight='bold',
    pad=20
)
ax2.legend(loc='upper right', fontsize=9)
ax2.grid(True, alpha=0.3, axis='y')

# Panel 3: Intraday volatility
ax3 = axes[2]
viz_price['daily_range'] = viz_price['high'] - viz_price['low']
viz_price['volatility'] = (viz_price['daily_range'] / viz_price['open']) * 100

ax3.bar(
    viz_price['date_local'],
    viz_price['volatility'],
    alpha=0.7,
    color='#34495e',
    width=0.8
)
ax3.set_ylabel('Intraday Volatility (%)', fontsize=12, fontweight='bold')
ax3.set_xlabel('Date', fontsize=12, fontweight='bold')
ax3.set_title(
    'Market Stress Indicator - Intraday Price Range',
    fontsize=14,
    fontweight='bold',
    pad=20
)
ax3.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('peg_break_timeline.png', dpi=300, bbox_inches='tight')
print("Successfully saved: peg_break_timeline.png")
plt.close()

# ==============================================================================
# VISUALIZATION 2: TRANSACTION VELOCITY
# ==============================================================================

if len(ustc_crisis_tx) > 0 and len(hourly_stats) > 0:
    print("\nCreating Visualization 2: Transaction Velocity...")
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    
    # Panel 1: Transaction volume
    ax1 = axes[0]
    ax1.fill_between(
        hourly_stats['datetime'],
        0,
        hourly_stats['tx_count'],
        alpha=0.6,
        color='#3498db',
        label='Transactions per Hour'
    )
    ax1.plot(
        hourly_stats['datetime'],
        hourly_stats['tx_count'],
        linewidth=2,
        color='#2980b9',
        alpha=0.8
    )
    
    ax1.set_ylabel('Transactions per Hour', fontsize=12, fontweight='bold')
    ax1.set_title(
        'Panic Propagation - USTC Transaction Volume During Crisis',
        fontsize=14,
        fontweight='bold',
        pad=20
    )
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Annotate peak
    peak_idx = hourly_stats['tx_count'].idxmax()
    peak = hourly_stats.loc[peak_idx]
    ax1.annotate(
        f"Peak: {peak['tx_count']:,.0f} tx/hr\n{peak['datetime'].strftime('%b %d, %H:%M')}",
        xy=(peak['datetime'], peak['tx_count']),
        xytext=(20, 30),
        textcoords='offset points',
        bbox=dict(boxstyle='round,pad=0.7', facecolor='#f39c12', alpha=0.8),
        arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.3', lw=2),
        fontsize=10,
        fontweight='bold'
    )
    
    # Panel 2: Network participants
    ax2 = axes[1]
    ax2.plot(
        hourly_stats['datetime'],
        hourly_stats['unique_senders'],
        linewidth=2,
        color='#e74c3c',
        marker='o',
        markersize=4,
        label='Unique Senders',
        alpha=0.8
    )
    ax2.plot(
        hourly_stats['datetime'],
        hourly_stats['unique_receivers'],
        linewidth=2,
        color='#27ae60',
        marker='s',
        markersize=4,
        label='Unique Receivers',
        alpha=0.8
    )
    ax2.plot(
        hourly_stats['datetime'],
        hourly_stats['total_participants'],
        linewidth=3,
        color='#8e44ad',
        linestyle='--',
        marker='D',
        markersize=5,
        label='Total Participants',
        alpha=0.9
    )
    
    ax2.set_ylabel('Unique Network Participants', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Date and Time (May 2022)', fontsize=12, fontweight='bold')
    ax2.set_title(
        'Network Contagion - Spread of Panic Across Users',
        fontsize=14,
        fontweight='bold',
        pad=20
    )
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('transaction_velocity.png', dpi=300, bbox_inches='tight')
    print("Successfully saved: transaction_velocity.png")
    plt.close()

print()

# ==============================================================================
# SUMMARY STATISTICS
# ==============================================================================

print("STEP 5: Summary Statistics")
print("-" * 80)

print("\nKey findings for presentation:")

if first_break is not None and collapse is not None:
    print("\n1. TIMING ANALYSIS:")
    print(f"   First deviation detected: {first_break['date_local'].strftime('%B %d, %Y')}")
    print(f"   Total collapse reached: {collapse['date_local'].strftime('%B %d, %Y')}")
    print(f"   Duration: {hours_to_collapse:.1f} hours ({days_to_collapse} days)")
    print(f"   Collapse velocity: {THRESHOLD_COLLAPSE / hours_to_collapse:.3f}% per hour")

if len(crisis_price) > 0:
    print("\n2. PRICE IMPACT:")
    print(f"   Initial price: ${crisis_price.iloc[0]['close']:.6f}")
    print(f"   Final price: ${crisis_price.iloc[-1]['close']:.6f}")
    print(f"   Minimum price: ${crisis_price['close'].min():.6f}")
    print(f"   Total depreciation: {((1 - crisis_price.iloc[-1]['close']) / 1.0 * 100):.2f}%")
    print(f"   Maximum deviation: {crisis_price['abs_deviation'].max():.2f}%")
    print(f"   Price volatility (std): ${crisis_price['close'].std():.6f}")

if len(ustc_crisis_tx) > 0:
    print("\n3. TRANSACTION ACTIVITY:")
    print(f"   Total crisis transactions: {len(ustc_crisis_tx):,}")
    print(f"   Peak day transactions: {peak_day['tx_count']:,.0f}")
    print(f"   Peak hour transactions: {peak_hour['tx_count']:,.0f}")
    if len(baseline_transactions) > 0:
        print(f"   Increase vs baseline: {peak_day['tx_count'] / baseline_daily_avg:.2f}x")
    print(f"   Total unique senders: {ustc_crisis_tx['from_address'].nunique():,}")
    print(f"   Total unique receivers: {ustc_crisis_tx['to_address'].nunique():,}")

if len(hourly_stats) > 0:
    print("\n4. NETWORK EFFECTS:")
    print(f"   Peak hour participants: {peak_hour['total_participants']:,.0f}")
    print(f"   Average hourly participants: {hourly_stats['total_participants'].mean():,.0f}")
    print(f"   Maximum transaction velocity: {hourly_stats['tx_velocity'].max():.1f}% change")

print()
print("=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
print("\nGenerated files:")
print("  - peg_break_timeline.png")
print("  - transaction_velocity.png")
print("\nThese visualizations can be used in the slide deck presentation.")
print("All statistics above are suitable for inclusion in the technical report.")
print()
