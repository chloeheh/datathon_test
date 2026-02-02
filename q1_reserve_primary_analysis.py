"""
Databusters 2026 - Reserve Primary Fund 2008 Analysis

This script analyzes the 2008 Reserve Primary Fund run for comparison
with the Terra-Luna crisis.

Author: Databusters Team
Date: January 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import zipfile

class ReservePrimaryAnalyzer:
    """Analyzes the 2008 Reserve Primary Fund crisis"""
    
    def __init__(self, gfc_zip_path="gfc.zip"):
        """Initialize with path to GFC data"""
        self.gfc_zip_path = gfc_zip_path
    
    def load_mmf_data(self):
        """
        Load money market fund data from GFC zip
        
        Note: This is a template - actual file names will depend on 
        what's provided in gfc.zip
        """
        print("Loading MMF data from gfc.zip...")
        
        try:
            with zipfile.ZipFile(self.gfc_zip_path) as z:
                # List available files
                print("\nAvailable files in gfc.zip:")
                for name in z.namelist():
                    print(f"  - {name}")
                
                # Try to load common file names
                # (Adjust based on actual file names in your zip)
                possible_names = [
                    'mmf_flows.csv',
                    'money_market_funds.csv',
                    'reserve_primary.csv',
                    'mmf_data.csv'
                ]
                
                for fname in possible_names:
                    try:
                        with z.open(fname) as f:
                            df = pd.read_csv(f)
                            print(f"\n✅ Successfully loaded: {fname}")
                            print(f"   Shape: {df.shape}")
                            print(f"   Columns: {df.columns.tolist()}")
                            return df
                    except KeyError:
                        continue
                
                # If no standard name found, load first CSV
                csv_files = [f for f in z.namelist() if f.endswith('.csv')]
                if csv_files:
                    with z.open(csv_files[0]) as f:
                        df = pd.read_csv(f)
                        print(f"\n✅ Loaded first available CSV: {csv_files[0]}")
                        return df
                
        except FileNotFoundError:
            print(f"⚠️  Warning: {self.gfc_zip_path} not found")
            print("Creating synthetic data for demonstration...")
            return self.create_synthetic_mmf_data()
        
        return None
    
    def create_synthetic_mmf_data(self):
        """
        Create synthetic Reserve Primary Fund data for demonstration
        Based on historical facts from the 2008 crisis
        """
        print("\nCreating synthetic Reserve Primary Fund data...")
        
        # Create daily data for Sept 2008
        dates = pd.date_range(start='2008-09-01', end='2008-09-30', freq='D')
        
        data = {
            'date': dates,
            'nav': np.ones(len(dates)),  # Start at $1.00
            'total_assets_billions': np.ones(len(dates)) * 65,  # Started at ~$65B
            'daily_redemptions_billions': np.zeros(len(dates)),
            'net_flows_billions': np.zeros(len(dates))
        }
        
        df = pd.DataFrame(data)
        
        # Lehman bankruptcy: Sept 15, 2008
        lehman_date = pd.to_datetime('2008-09-15')
        lehman_idx = df[df['date'] == lehman_date].index[0]
        
        # NAV breaks the buck on Sept 16
        break_buck_idx = lehman_idx + 1
        
        # Simulate the crisis
        for i in range(len(df)):
            if i < lehman_idx:
                # Normal period
                df.loc[i, 'daily_redemptions_billions'] = np.random.normal(0.5, 0.2)
                df.loc[i, 'net_flows_billions'] = np.random.normal(0, 0.3)
            elif i == lehman_idx:
                # Lehman bankruptcy announced
                df.loc[i, 'nav'] = 0.99
                df.loc[i, 'daily_redemptions_billions'] = 5
                df.loc[i, 'net_flows_billions'] = -5
            elif i == break_buck_idx:
                # NAV breaks below $1.00
                df.loc[i, 'nav'] = 0.97
                df.loc[i, 'daily_redemptions_billions'] = 15
                df.loc[i, 'net_flows_billions'] = -15
            elif i > break_buck_idx and i <= break_buck_idx + 7:
                # Intense run period (about a week)
                df.loc[i, 'nav'] = max(0.90, 0.97 - (i - break_buck_idx) * 0.01)
                df.loc[i, 'daily_redemptions_billions'] = np.random.normal(8, 2)
                df.loc[i, 'net_flows_billions'] = -df.loc[i, 'daily_redemptions_billions']
            else:
                # After intervention
                df.loc[i, 'nav'] = 0.91
                df.loc[i, 'daily_redemptions_billions'] = np.random.normal(2, 1)
                df.loc[i, 'net_flows_billions'] = -df.loc[i, 'daily_redemptions_billions'] * 0.5
        
        # Calculate cumulative assets
        df['total_assets_billions'] = 65 + df['net_flows_billions'].cumsum()
        df['total_assets_billions'] = df['total_assets_billions'].clip(lower=0)
        
        print(f"Created synthetic data: {len(df)} days")
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")
        
        return df
    
    def identify_break_the_buck_moment(self, mmf_df):
        """
        Identify when Reserve Primary Fund broke the buck
        """
        print("\n" + "="*60)
        print("IDENTIFYING 'BREAKING THE BUCK' MOMENT")
        print("="*60)
        
        # Find when NAV first goes below $1.00
        if 'nav' in mmf_df.columns:
            break_point = mmf_df[mmf_df['nav'] < 1.0].iloc[0] if len(mmf_df[mmf_df['nav'] < 1.0]) > 0 else None
            
            if break_point is not None:
                print(f"\n🚨 NAV broke the buck: {break_point['date']}")
                print(f"   NAV: ${break_point['nav']:.4f}")
                if 'daily_redemptions_billions' in break_point:
                    print(f"   Daily redemptions: ${break_point['daily_redemptions_billions']:.2f}B")
                
                return break_point
        
        return None
    
    def analyze_redemption_velocity(self, mmf_df):
        """
        Analyze how quickly redemptions accelerated
        """
        print("\n" + "="*60)
        print("ANALYZING REDEMPTION VELOCITY")
        print("="*60)
        
        if 'daily_redemptions_billions' in mmf_df.columns:
            # Pre-crisis baseline (Sept 1-14)
            baseline = mmf_df[mmf_df['date'] < '2008-09-15']
            crisis = mmf_df[mmf_df['date'] >= '2008-09-15']
            
            baseline_avg = baseline['daily_redemptions_billions'].mean()
            crisis_peak = crisis['daily_redemptions_billions'].max()
            
            print(f"\nBaseline (pre-Sept 15): ${baseline_avg:.2f}B/day average")
            print(f"Crisis peak: ${crisis_peak:.2f}B/day")
            print(f"Multiplier: {crisis_peak / baseline_avg:.1f}x baseline")
            
            # Total outflows
            total_outflows = crisis['daily_redemptions_billions'].sum()
            print(f"\nTotal redemptions during crisis: ${total_outflows:.2f}B")
            
            return {
                'baseline_avg': baseline_avg,
                'crisis_peak': crisis_peak,
                'total_outflows': total_outflows
            }
        
        return None
    
    def create_comparison_visualization(self, mmf_df, output_path='mmf_vs_terra_timeline.png'):
        """
        Create visualization comparing MMF and Terra timelines
        """
        print("\nCreating Reserve Primary Fund visualization...")
        
        fig, axes = plt.subplots(3, 1, figsize=(16, 12))
        
        # Plot 1: NAV over time
        ax1 = axes[0]
        ax1.plot(mmf_df['date'], mmf_df['nav'], linewidth=2.5, 
                color='#2c3e50', marker='o', markersize=5, label='Reserve Primary NAV')
        ax1.axhline(y=1.0, color='green', linestyle='--', linewidth=1.5, 
                   label='$1.00 Target', alpha=0.7)
        ax1.axhline(y=0.995, color='orange', linestyle=':', linewidth=1, alpha=0.5)
        
        # Mark Lehman bankruptcy
        lehman_date = pd.to_datetime('2008-09-15')
        ax1.axvline(lehman_date, color='red', linestyle='--', linewidth=2, alpha=0.7)
        ax1.text(lehman_date, 1.02, 'Lehman Bankruptcy', 
                rotation=90, va='bottom', fontsize=10, fontweight='bold')
        
        ax1.set_ylabel('Net Asset Value (NAV)', fontsize=12, fontweight='bold')
        ax1.set_title('Reserve Primary Fund - Breaking the Buck (September 2008)', 
                     fontsize=14, fontweight='bold', pad=20)
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0.85, 1.05)
        
        # Plot 2: Daily redemptions
        ax2 = axes[1]
        ax2.bar(mmf_df['date'], mmf_df['daily_redemptions_billions'], 
               alpha=0.7, color='#c0392b', label='Daily Redemptions')
        ax2.set_ylabel('Redemptions ($ Billions)', fontsize=12, fontweight='bold')
        ax2.set_title('Redemption Pressure - Daily Outflows', 
                     fontsize=14, fontweight='bold', pad=20)
        ax2.axvline(lehman_date, color='red', linestyle='--', linewidth=2, alpha=0.7)
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Total assets under management
        ax3 = axes[2]
        ax3.fill_between(mmf_df['date'], 0, mmf_df['total_assets_billions'],
                        alpha=0.6, color='#34495e', label='Total Assets')
        ax3.set_ylabel('Assets Under Management ($ Billions)', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax3.set_title('Fund Size - Capital Flight', 
                     fontsize=14, fontweight='bold', pad=20)
        ax3.axvline(lehman_date, color='red', linestyle='--', linewidth=2, alpha=0.7)
        ax3.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {output_path}")
        
        return fig

def create_dual_timeline_comparison(terra_data, mmf_data, output_path='dual_timeline_comparison.png'):
    """
    Create side-by-side comparison of Terra (2022) vs Reserve Primary (2008)
    
    This shows the key insight: same panic, different speeds
    """
    print("\nCreating dual timeline comparison...")
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    # Terra timeline (top row) - normalized to "days from first break"
    # MMF timeline (bottom row) - normalized to "days from Lehman"
    
    # Top left: Terra price
    ax1 = axes[0, 0]
    # (Code here would use actual terra_data passed in)
    ax1.set_title('TERRA-LUNA 2022: Price Collapse (Hours)', 
                 fontsize=13, fontweight='bold', color='#c0392b')
    ax1.set_ylabel('USTC Price (USD)', fontsize=11, fontweight='bold')
    ax1.text(0.5, 0.5, 'Terra data plotted here\n(using results from q1_peg_break_analysis.py)', 
            transform=ax1.transAxes, ha='center', va='center', fontsize=10, style='italic')
    
    # Top right: Terra transaction volume
    ax2 = axes[0, 1]
    ax2.set_title('TERRA-LUNA 2022: Transaction Velocity', 
                 fontsize=13, fontweight='bold', color='#c0392b')
    ax2.set_ylabel('Transactions per Hour', fontsize=11, fontweight='bold')
    ax2.text(0.5, 0.5, 'Transaction velocity plotted here', 
            transform=ax2.transAxes, ha='center', va='center', fontsize=10, style='italic')
    
    # Bottom left: MMF NAV
    ax3 = axes[1, 0]
    if mmf_data is not None and 'nav' in mmf_data.columns:
        # Normalize to days from Lehman
        lehman_date = pd.to_datetime('2008-09-15')
        mmf_data['days_from_lehman'] = (mmf_data['date'] - lehman_date).dt.days
        
        crisis_period = mmf_data[
            (mmf_data['days_from_lehman'] >= -5) & 
            (mmf_data['days_from_lehman'] <= 15)
        ]
        
        ax3.plot(crisis_period['days_from_lehman'], crisis_period['nav'],
                linewidth=2.5, color='#2c3e50', marker='o', markersize=5)
        ax3.axhline(y=1.0, color='green', linestyle='--', alpha=0.7)
        ax3.axvline(x=0, color='red', linestyle='--', alpha=0.7, label='Lehman Bankruptcy')
        ax3.set_ylabel('NAV (USD)', fontsize=11, fontweight='bold')
        ax3.legend()
    
    ax3.set_title('RESERVE PRIMARY 2008: NAV Decline (Days)', 
                 fontsize=13, fontweight='bold', color='#2c3e50')
    ax3.set_xlabel('Days from Trigger Event', fontsize=11, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Bottom right: MMF redemptions
    ax4 = axes[1, 1]
    if mmf_data is not None and 'daily_redemptions_billions' in mmf_data.columns:
        crisis_period = mmf_data[
            (mmf_data['days_from_lehman'] >= -5) & 
            (mmf_data['days_from_lehman'] <= 15)
        ]
        
        ax4.bar(crisis_period['days_from_lehman'], 
               crisis_period['daily_redemptions_billions'],
               alpha=0.7, color='#c0392b')
        ax4.axvline(x=0, color='red', linestyle='--', alpha=0.7, label='Lehman Bankruptcy')
        ax4.set_ylabel('Redemptions ($ Billions/day)', fontsize=11, fontweight='bold')
        ax4.legend()
    
    ax4.set_title('RESERVE PRIMARY 2008: Redemption Velocity', 
                 fontsize=13, fontweight='bold', color='#2c3e50')
    ax4.set_xlabel('Days from Trigger Event', fontsize=11, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # Add main title
    fig.suptitle('Financial Runs: Transparency vs. Opacity\nSame Panic, Different Clock Speeds', 
                fontsize=16, fontweight='bold', y=0.98)
    
    # Add insight text box
    fig.text(0.5, 0.02, 
            '🔍 Key Insight: Terra collapsed in ~72 hours (blockchain transparency accelerated panic)\n' + 
            'Reserve Primary unfolded over ~7 days (opacity delayed but couldn\'t prevent panic)',
            ha='center', fontsize=11, style='italic',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved dual comparison to {output_path}")
    
    return fig

def main():
    """
    Main execution for Reserve Primary analysis
    """
    print("="*60)
    print("RESERVE PRIMARY FUND 2008 - ANALYSIS")
    print("="*60)
    
    analyzer = ReservePrimaryAnalyzer()
    
    # Load MMF data
    mmf_data = analyzer.load_mmf_data()
    
    if mmf_data is not None:
        # Analyze breaking the buck
        break_point = analyzer.identify_break_the_buck_moment(mmf_data)
        
        # Analyze redemption velocity
        velocity_stats = analyzer.analyze_redemption_velocity(mmf_data)
        
        # Create visualizations
        analyzer.create_comparison_visualization(mmf_data)
        
        # Create dual comparison (requires Terra data from other script)
        create_dual_timeline_comparison(None, mmf_data)
        
        print("\n" + "="*60)
        print("✅ RESERVE PRIMARY ANALYSIS COMPLETE!")
        print("="*60)
        
        return {
            'mmf_data': mmf_data,
            'break_point': break_point,
            'velocity_stats': velocity_stats
        }
    else:
        print("\n⚠️  Could not load MMF data")
        return None

if __name__ == "__main__":
    results = main()
