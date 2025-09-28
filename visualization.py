import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class OptionsVisualization:
    """
    Comprehensive visualization suite for options pricing and trading strategies.
    """

    def __init__(self, figsize: tuple = (12, 8)):
        self.figsize = figsize
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    def plot_option_pricing_comparison(self, pricing_results: pd.DataFrame, save_path: Optional[str] = None):
        """
        Visualize comparison between different pricing models.

        Args:
            pricing_results: DataFrame from PricingValidator.compare_pricing_models
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Option Pricing Models Comparison', fontsize=16, fontweight='bold')

        # 1. Price comparison scatter plot
        axes[0, 0].scatter(pricing_results['bs_price'], pricing_results['binomial_price'],
                          alpha=0.6, label='Binomial vs BS', color=self.colors[0])
        axes[0, 0].scatter(pricing_results['bs_price'], pricing_results['mc_price'],
                          alpha=0.6, label='Monte Carlo vs BS', color=self.colors[1])

        # Add perfect correlation line
        min_price = min(pricing_results['bs_price'].min(), pricing_results['binomial_price'].min())
        max_price = max(pricing_results['bs_price'].max(), pricing_results['binomial_price'].max())
        axes[0, 0].plot([min_price, max_price], [min_price, max_price], 'k--', alpha=0.5)

        axes[0, 0].set_xlabel('Black-Scholes Price')
        axes[0, 0].set_ylabel('Model Price')
        axes[0, 0].set_title('Price Correlation Between Models')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Pricing errors by moneyness
        call_data = pricing_results[pricing_results['option_type'] == 'call']
        put_data = pricing_results[pricing_results['option_type'] == 'put']

        axes[0, 1].scatter(call_data['moneyness'], call_data['bs_binomial_diff'],
                          alpha=0.6, label='Call Options', color=self.colors[2])
        axes[0, 1].scatter(put_data['moneyness'], put_data['bs_binomial_diff'],
                          alpha=0.6, label='Put Options', color=self.colors[3])

        axes[0, 1].set_xlabel('Moneyness (S/K)')
        axes[0, 1].set_ylabel('|BS - Binomial| Price Difference')
        axes[0, 1].set_title('Pricing Error by Moneyness')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Monte Carlo standard error
        axes[1, 0].hist(pricing_results['mc_std_error'], bins=30, alpha=0.7,
                       color=self.colors[4], edgecolor='black')
        axes[1, 0].set_xlabel('Monte Carlo Standard Error')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Distribution of Monte Carlo Standard Errors')
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Greeks visualization
        greeks_data = pricing_results[['delta', 'gamma', 'theta', 'vega', 'moneyness']].copy()
        greeks_data = greeks_data[greeks_data['moneyness'].between(0.8, 1.2)]  # Focus on ATM options

        scatter = axes[1, 1].scatter(greeks_data['moneyness'], greeks_data['delta'],
                                   c=greeks_data['gamma'], cmap='viridis', alpha=0.7)
        axes[1, 1].set_xlabel('Moneyness (S/K)')
        axes[1, 1].set_ylabel('Delta')
        axes[1, 1].set_title('Delta vs Moneyness (colored by Gamma)')
        plt.colorbar(scatter, ax=axes[1, 1], label='Gamma')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_model_convergence(self, convergence_data: pd.DataFrame, save_path: Optional[str] = None):
        """
        Visualize model convergence analysis.

        Args:
            convergence_data: DataFrame from PricingValidator.analyze_model_convergence
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('Option Pricing Model Convergence Analysis', fontsize=16, fontweight='bold')

        # Binomial tree convergence
        binomial_data = convergence_data[convergence_data['model'] == 'Binomial']
        axes[0].plot(binomial_data['parameter'], binomial_data['error_vs_bs'],
                    marker='o', linewidth=2, color=self.colors[0])
        axes[0].set_xlabel('Number of Time Steps')
        axes[0].set_ylabel('|Price - Black-Scholes|')
        axes[0].set_title('Binomial Tree Convergence')
        axes[0].grid(True, alpha=0.3)

        # Monte Carlo convergence
        mc_data = convergence_data[convergence_data['model'] == 'Monte Carlo']
        axes[1].plot(mc_data['parameter'], mc_data['error_vs_bs'],
                    marker='o', linewidth=2, color=self.colors[1], label='Error vs BS')

        # Add standard error bands
        if 'std_error' in mc_data.columns:
            axes[1].fill_between(mc_data['parameter'],
                                mc_data['error_vs_bs'] - mc_data['std_error'],
                                mc_data['error_vs_bs'] + mc_data['std_error'],
                                alpha=0.3, color=self.colors[1], label='±1 Std Error')

        axes[1].set_xlabel('Number of Simulations')
        axes[1].set_ylabel('|Price - Black-Scholes|')
        axes[1].set_title('Monte Carlo Convergence')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_strategy_performance(self, backtest_results: Dict, save_path: Optional[str] = None):
        """
        Visualize strategy performance comparison.

        Args:
            backtest_results: Results from OptionBacktester.run_comprehensive_backtest
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Options Trading Strategies Performance Analysis', fontsize=16, fontweight='bold')

        # 1. Cumulative returns comparison
        symbols = list(backtest_results['delta_hedge'].keys())
        for i, symbol in enumerate(symbols[:3]):  # Show first 3 symbols
            if symbol in backtest_results['delta_hedge']:
                dh_data = backtest_results['delta_hedge'][symbol]['portfolio_history']
                wheel_data = backtest_results['wheel'][symbol]['portfolio_history']
                benchmark = backtest_results['benchmark'][symbol]

                axes[0, 0].plot(dh_data.index, dh_data['Cumulative_Returns'] * 100,
                              label=f'{symbol} Delta Hedge', alpha=0.8)
                axes[0, 0].plot(wheel_data.index, wheel_data['Cumulative_Returns'] * 100,
                              label=f'{symbol} Wheel', alpha=0.8, linestyle='--')

        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Cumulative Returns (%)')
        axes[0, 0].set_title('Cumulative Returns Comparison')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Risk-return scatter plot
        strategy_data = []
        for symbol in symbols:
            if symbol in backtest_results['delta_hedge']:
                dh = backtest_results['delta_hedge'][symbol]
                strategy_data.append({
                    'Symbol': symbol,
                    'Strategy': 'Delta Hedge',
                    'Annual Return': dh['annual_return'] * 100,
                    'Volatility': dh['volatility'] * 100,
                    'Sharpe Ratio': dh['sharpe_ratio']
                })

            if symbol in backtest_results['wheel']:
                wheel = backtest_results['wheel'][symbol]
                strategy_data.append({
                    'Symbol': symbol,
                    'Strategy': 'Wheel',
                    'Annual Return': wheel['annual_return'] * 100,
                    'Volatility': wheel['volatility'] * 100,
                    'Sharpe Ratio': wheel['sharpe_ratio']
                })

            if symbol in backtest_results['benchmark']:
                bench = backtest_results['benchmark'][symbol]
                strategy_data.append({
                    'Symbol': symbol,
                    'Strategy': 'Buy & Hold',
                    'Annual Return': bench['annual_return'] * 100,
                    'Volatility': bench['volatility'] * 100,
                    'Sharpe Ratio': bench['sharpe_ratio']
                })

        strategy_df = pd.DataFrame(strategy_data)

        for strategy in strategy_df['Strategy'].unique():
            subset = strategy_df[strategy_df['Strategy'] == strategy]
            axes[0, 1].scatter(subset['Volatility'], subset['Annual Return'],
                             label=strategy, alpha=0.7, s=60)

        axes[0, 1].set_xlabel('Volatility (%)')
        axes[0, 1].set_ylabel('Annual Return (%)')
        axes[0, 1].set_title('Risk-Return Profile')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Sharpe ratio comparison
        sharpe_comparison = strategy_df.pivot(index='Symbol', columns='Strategy', values='Sharpe Ratio')
        sharpe_comparison.plot(kind='bar', ax=axes[1, 0], width=0.8)
        axes[1, 0].set_xlabel('Symbol')
        axes[1, 0].set_ylabel('Sharpe Ratio')
        axes[1, 0].set_title('Sharpe Ratio Comparison by Symbol')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].tick_params(axis='x', rotation=45)

        # 4. Maximum drawdown comparison
        drawdown_data = []
        for symbol in symbols:
            if symbol in backtest_results['delta_hedge']:
                drawdown_data.append({
                    'Symbol': symbol,
                    'Delta Hedge': backtest_results['delta_hedge'][symbol]['max_drawdown'] * 100
                })
            if symbol in backtest_results['wheel']:
                drawdown_data[-1]['Wheel'] = backtest_results['wheel'][symbol]['max_drawdown'] * 100
            if symbol in backtest_results['benchmark']:
                drawdown_data[-1]['Buy & Hold'] = backtest_results['benchmark'][symbol]['max_drawdown'] * 100

        dd_df = pd.DataFrame(drawdown_data).set_index('Symbol')
        dd_df.plot(kind='bar', ax=axes[1, 1], width=0.8)
        axes[1, 1].set_xlabel('Symbol')
        axes[1, 1].set_ylabel('Maximum Drawdown (%)')
        axes[1, 1].set_title('Maximum Drawdown Comparison')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].tick_params(axis='x', rotation=45)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def create_interactive_dashboard(self, backtest_results: Dict, save_path: Optional[str] = None):
        """
        Create an interactive dashboard using Plotly.

        Args:
            backtest_results: Results from OptionBacktester.run_comprehensive_backtest
            save_path: Path to save the HTML file
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Portfolio Performance Over Time', 'Risk-Return Analysis',
                           'Strategy Performance Metrics', 'Monthly Returns Heatmap'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )

        # 1. Portfolio performance over time
        symbols = list(backtest_results['delta_hedge'].keys())
        for symbol in symbols[:3]:  # Show first 3 symbols
            if symbol in backtest_results['delta_hedge']:
                dh_data = backtest_results['delta_hedge'][symbol]['portfolio_history']
                fig.add_trace(
                    go.Scatter(x=dh_data.index, y=dh_data['Cumulative_Returns'] * 100,
                             name=f'{symbol} Delta Hedge', line=dict(width=2)),
                    row=1, col=1
                )

            if symbol in backtest_results['wheel']:
                wheel_data = backtest_results['wheel'][symbol]['portfolio_history']
                fig.add_trace(
                    go.Scatter(x=wheel_data.index, y=wheel_data['Cumulative_Returns'] * 100,
                             name=f'{symbol} Wheel', line=dict(width=2, dash='dash')),
                    row=1, col=1
                )

        # 2. Risk-return scatter
        strategy_data = []
        for symbol in symbols:
            if symbol in backtest_results['delta_hedge']:
                dh = backtest_results['delta_hedge'][symbol]
                strategy_data.append({
                    'Symbol': symbol,
                    'Strategy': 'Delta Hedge',
                    'Annual_Return': dh['annual_return'] * 100,
                    'Volatility': dh['volatility'] * 100,
                    'Sharpe_Ratio': dh['sharpe_ratio']
                })

            if symbol in backtest_results['wheel']:
                wheel = backtest_results['wheel'][symbol]
                strategy_data.append({
                    'Symbol': symbol,
                    'Strategy': 'Wheel',
                    'Annual_Return': wheel['annual_return'] * 100,
                    'Volatility': wheel['volatility'] * 100,
                    'Sharpe_Ratio': wheel['sharpe_ratio']
                })

        strategy_df = pd.DataFrame(strategy_data)

        for strategy in strategy_df['Strategy'].unique():
            subset = strategy_df[strategy_df['Strategy'] == strategy]
            fig.add_trace(
                go.Scatter(x=subset['Volatility'], y=subset['Annual_Return'],
                         mode='markers', name=strategy,
                         text=subset['Symbol'], textposition='top center',
                         marker=dict(size=10)),
                row=1, col=2
            )

        # 3. Performance metrics bar chart
        metrics_data = []
        for symbol in symbols:
            for strategy_name, strategy_results in [('Delta Hedge', backtest_results['delta_hedge']),
                                                   ('Wheel', backtest_results['wheel'])]:
                if symbol in strategy_results:
                    metrics_data.append({
                        'Symbol': symbol,
                        'Strategy': strategy_name,
                        'Sharpe_Ratio': strategy_results[symbol]['sharpe_ratio'],
                        'Max_Drawdown': strategy_results[symbol]['max_drawdown'] * 100
                    })

        metrics_df = pd.DataFrame(metrics_data)

        for strategy in metrics_df['Strategy'].unique():
            subset = metrics_df[metrics_df['Strategy'] == strategy]
            fig.add_trace(
                go.Bar(x=subset['Symbol'], y=subset['Sharpe_Ratio'],
                      name=f'{strategy} Sharpe', showlegend=False),
                row=2, col=1
            )

        # Update layout
        fig.update_layout(
            title_text="Options Trading Strategies - Interactive Dashboard",
            title_x=0.5,
            height=800,
            showlegend=True
        )

        # Update axes labels
        fig.update_xaxes(title_text="Date", row=1, col=1)
        fig.update_yaxes(title_text="Cumulative Returns (%)", row=1, col=1)

        fig.update_xaxes(title_text="Volatility (%)", row=1, col=2)
        fig.update_yaxes(title_text="Annual Return (%)", row=1, col=2)

        fig.update_xaxes(title_text="Symbol", row=2, col=1)
        fig.update_yaxes(title_text="Sharpe Ratio", row=2, col=1)

        if save_path:
            fig.write_html(save_path)

        return fig

    def plot_greeks_surface(self, symbol: str, option_type: str = 'call',
                           save_path: Optional[str] = None):
        """
        Create 3D surface plot of option Greeks.

        Args:
            symbol: Stock symbol for current price
            option_type: 'call' or 'put'
            save_path: Path to save the plot
        """
        from option_pricing import BlackScholes
        from market_data import MarketDataProvider

        # Get market data
        market_data = MarketDataProvider()
        S = market_data.get_current_price(symbol)
        volatility = market_data.calculate_historical_volatility(symbol)
        r = market_data.get_risk_free_rate()

        # Create parameter grids
        spot_range = np.linspace(S * 0.8, S * 1.2, 20)
        time_range = np.linspace(0.02, 1.0, 20)  # 1 week to 1 year
        S_grid, T_grid = np.meshgrid(spot_range, time_range)

        # Calculate Greeks
        K = S  # ATM option
        delta_grid = np.zeros_like(S_grid)
        gamma_grid = np.zeros_like(S_grid)
        theta_grid = np.zeros_like(S_grid)
        vega_grid = np.zeros_like(S_grid)

        for i in range(len(spot_range)):
            for j in range(len(time_range)):
                S_val = S_grid[j, i]
                T_val = T_grid[j, i]

                delta_grid[j, i] = BlackScholes.delta(S_val, K, T_val, r, volatility, option_type)
                gamma_grid[j, i] = BlackScholes.gamma(S_val, K, T_val, r, volatility)
                theta_grid[j, i] = BlackScholes.theta(S_val, K, T_val, r, volatility, option_type)
                vega_grid[j, i] = BlackScholes.vega(S_val, K, T_val, r, volatility)

        # Create 3D surface plots
        fig = plt.figure(figsize=(16, 12))

        # Delta surface
        ax1 = fig.add_subplot(2, 2, 1, projection='3d')
        surf1 = ax1.plot_surface(S_grid, T_grid, delta_grid, cmap='viridis', alpha=0.8)
        ax1.set_xlabel('Stock Price')
        ax1.set_ylabel('Time to Expiration')
        ax1.set_zlabel('Delta')
        ax1.set_title(f'{option_type.title()} Option Delta Surface')

        # Gamma surface
        ax2 = fig.add_subplot(2, 2, 2, projection='3d')
        surf2 = ax2.plot_surface(S_grid, T_grid, gamma_grid, cmap='plasma', alpha=0.8)
        ax2.set_xlabel('Stock Price')
        ax2.set_ylabel('Time to Expiration')
        ax2.set_zlabel('Gamma')
        ax2.set_title('Option Gamma Surface')

        # Theta surface
        ax3 = fig.add_subplot(2, 2, 3, projection='3d')
        surf3 = ax3.plot_surface(S_grid, T_grid, theta_grid, cmap='coolwarm', alpha=0.8)
        ax3.set_xlabel('Stock Price')
        ax3.set_ylabel('Time to Expiration')
        ax3.set_zlabel('Theta')
        ax3.set_title('Option Theta Surface')

        # Vega surface
        ax4 = fig.add_subplot(2, 2, 4, projection='3d')
        surf4 = ax4.plot_surface(S_grid, T_grid, vega_grid, cmap='magma', alpha=0.8)
        ax4.set_xlabel('Stock Price')
        ax4.set_ylabel('Time to Expiration')
        ax4.set_zlabel('Vega')
        ax4.set_title('Option Vega Surface')

        plt.suptitle(f'Option Greeks 3D Surfaces - {symbol} ({option_type.title()})',
                    fontsize=16, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def generate_performance_report(self, backtest_results: Dict, save_path: Optional[str] = None):
        """
        Generate a comprehensive performance report.

        Args:
            backtest_results: Results from comprehensive backtest
            save_path: Path to save the report
        """
        report = []
        report.append("=" * 80)
        report.append("OPTIONS TRADING STRATEGIES - PERFORMANCE REPORT")
        report.append("=" * 80)
        report.append("")

        # Summary statistics
        summary = backtest_results['summary']
        report.append("EXECUTIVE SUMMARY")
        report.append("-" * 20)
        report.append(f"Total symbols tested: {summary['total_symbols_tested']}")
        report.append(f"Strategies outperformed benchmark: {summary['strategies_outperformed_benchmark']}")
        report.append("")
        report.append(f"Average Annual Returns:")
        report.append(f"  Delta Hedge Strategy: {summary['delta_hedge_avg_return']:.2%}")
        report.append(f"  Wheel Strategy: {summary['wheel_avg_return']:.2%}")
        report.append(f"  Buy & Hold Benchmark: {summary['benchmark_avg_return']:.2%}")
        report.append("")
        report.append(f"Average Sharpe Ratios:")
        report.append(f"  Delta Hedge Strategy: {summary['delta_hedge_avg_sharpe']:.3f}")
        report.append(f"  Wheel Strategy: {summary['wheel_avg_sharpe']:.3f}")
        report.append(f"  Buy & Hold Benchmark: {summary['benchmark_avg_sharpe']:.3f}")
        report.append("")

        # Detailed results by symbol
        report.append("DETAILED RESULTS BY SYMBOL")
        report.append("-" * 30)

        symbols = list(backtest_results['delta_hedge'].keys())
        for symbol in symbols:
            report.append(f"\n{symbol}:")
            report.append("=" * (len(symbol) + 1))

            # Delta hedge results
            if symbol in backtest_results['delta_hedge']:
                dh = backtest_results['delta_hedge'][symbol]
                report.append("Delta Hedge Strategy:")
                report.append(f"  Total Return: {dh['total_return']:.2%}")
                report.append(f"  Annual Return: {dh['annual_return']:.2%}")
                report.append(f"  Volatility: {dh['volatility']:.2%}")
                report.append(f"  Sharpe Ratio: {dh['sharpe_ratio']:.3f}")
                report.append(f"  Max Drawdown: {dh['max_drawdown']:.2%}")
                report.append(f"  Total Trades: {dh['total_trades']}")

            # Wheel strategy results
            if symbol in backtest_results['wheel']:
                wheel = backtest_results['wheel'][symbol]
                report.append("Wheel Strategy:")
                report.append(f"  Total Return: {wheel['total_return']:.2%}")
                report.append(f"  Annual Return: {wheel['annual_return']:.2%}")
                report.append(f"  Volatility: {wheel['volatility']:.2%}")
                report.append(f"  Sharpe Ratio: {wheel['sharpe_ratio']:.3f}")
                report.append(f"  Max Drawdown: {wheel['max_drawdown']:.2%}")
                report.append(f"  Total Trades: {wheel['total_trades']}")

            # Benchmark results
            if symbol in backtest_results['benchmark']:
                bench = backtest_results['benchmark'][symbol]
                report.append("Buy & Hold Benchmark:")
                report.append(f"  Total Return: {bench['total_return']:.2%}")
                report.append(f"  Annual Return: {bench['annual_return']:.2%}")
                report.append(f"  Volatility: {bench['volatility']:.2%}")
                report.append(f"  Sharpe Ratio: {bench['sharpe_ratio']:.3f}")
                report.append(f"  Max Drawdown: {bench['max_drawdown']:.2%}")

        report.append("")
        report.append("=" * 80)
        report.append(f"Report generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("=" * 80)

        report_text = "\n".join(report)

        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)

        return report_text