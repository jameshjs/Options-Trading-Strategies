#!/usr/bin/env python3
"""
Options Pricing & Trading Strategies Project
===========================================

A comprehensive implementation of option pricing models and trading strategies
including Black-Scholes, Binomial Tree, and Monte Carlo models, with backtesting
of delta-hedged portfolios and options wheel strategies.

Author: Claude
Date: 2024
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from option_pricing import BlackScholes, BinomialTree, MonteCarlo
from market_data import MarketDataProvider, PricingValidator
from trading_strategies import DeltaHedgedPortfolio, OptionsWheelStrategy
from backtesting import OptionBacktester
from visualization import OptionsVisualization


def demonstrate_option_pricing():
    """Demonstrate option pricing models with validation."""
    print("=" * 80)
    print("OPTION PRICING MODELS DEMONSTRATION")
    print("=" * 80)

    # Example parameters
    S = 100  # Current stock price
    K = 100  # Strike price
    T = 0.25  # 3 months to expiration
    r = 0.05  # 5% risk-free rate
    sigma = 0.20  # 20% volatility

    print(f"Parameters: S=${S}, K=${K}, T={T:.2f} years, r={r:.1%}, σ={sigma:.1%}")
    print("-" * 50)

    # Black-Scholes pricing
    bs_call = BlackScholes.call_price(S, K, T, r, sigma)
    bs_put = BlackScholes.put_price(S, K, T, r, sigma)

    print("BLACK-SCHOLES MODEL:")
    print(f"Call Price: ${bs_call:.4f}")
    print(f"Put Price:  ${bs_put:.4f}")

    # Greeks
    call_delta = BlackScholes.delta(S, K, T, r, sigma, 'call')
    put_delta = BlackScholes.delta(S, K, T, r, sigma, 'put')
    gamma = BlackScholes.gamma(S, K, T, r, sigma)
    call_theta = BlackScholes.theta(S, K, T, r, sigma, 'call')
    vega = BlackScholes.vega(S, K, T, r, sigma)

    print(f"Call Delta: {call_delta:.4f}")
    print(f"Put Delta:  {put_delta:.4f}")
    print(f"Gamma:      {gamma:.6f}")
    print(f"Theta:      {call_theta:.4f} (per day)")
    print(f"Vega:       {vega:.4f}")
    print()

    # Binomial tree pricing
    binomial_call = BinomialTree.price_option(S, K, T, r, sigma, 100, 'call', 'european')
    binomial_put = BinomialTree.price_option(S, K, T, r, sigma, 100, 'put', 'european')
    american_call = BinomialTree.price_option(S, K, T, r, sigma, 100, 'call', 'american')
    american_put = BinomialTree.price_option(S, K, T, r, sigma, 100, 'put', 'american')

    print("BINOMIAL TREE MODEL (100 steps):")
    print(f"European Call: ${binomial_call:.4f}")
    print(f"European Put:  ${binomial_put:.4f}")
    print(f"American Call: ${american_call:.4f}")
    print(f"American Put:  ${american_put:.4f}")
    print()

    # Monte Carlo pricing
    mc_call, mc_call_se = MonteCarlo.price_european_option(S, K, T, r, sigma, 100000, 'call', 42)
    mc_put, mc_put_se = MonteCarlo.price_european_option(S, K, T, r, sigma, 100000, 'put', 42)

    print("MONTE CARLO MODEL (100,000 simulations):")
    print(f"Call Price: ${mc_call:.4f} ± {mc_call_se:.4f}")
    print(f"Put Price:  ${mc_put:.4f} ± {mc_put_se:.4f}")
    print()

    # Model comparison
    print("MODEL COMPARISON:")
    print(f"Call Price Differences:")
    print(f"  |BS - Binomial|: ${abs(bs_call - binomial_call):.4f}")
    print(f"  |BS - Monte Carlo|: ${abs(bs_call - mc_call):.4f}")
    print(f"Put Price Differences:")
    print(f"  |BS - Binomial|: ${abs(bs_put - binomial_put):.4f}")
    print(f"  |BS - Monte Carlo|: ${abs(bs_put - mc_put):.4f}")
    print()


def validate_against_market_data():
    """Validate pricing models against simulated market data."""
    print("=" * 80)
    print("MARKET DATA VALIDATION")
    print("=" * 80)

    # Initialize market data provider and validator
    market_data = MarketDataProvider()
    validator = PricingValidator(market_data)

    # Test with AAPL
    symbol = "AAPL"
    print(f"Validating pricing models for {symbol}...")

    try:
        # Compare pricing models
        validation_results = validator.compare_pricing_models(symbol, save_results=True)

        if not validation_results.empty:
            # Calculate accuracy metrics
            accuracy_metrics = validator.calculate_pricing_accuracy(validation_results)

            print(f"Validation completed for {accuracy_metrics['total_options_priced']} options")
            print(f"Average BS-Binomial difference: ${accuracy_metrics['avg_bs_binomial_diff']:.4f}")
            print(f"Average BS-Monte Carlo difference: ${accuracy_metrics['avg_bs_mc_diff']:.4f}")
            print(f"Average Monte Carlo std error: ${accuracy_metrics['avg_mc_std_error']:.4f}")
            print()

            # Analyze convergence
            convergence_data = validator.analyze_model_convergence(symbol)
            print(f"Convergence analysis completed with {len(convergence_data)} data points")
            print()

        else:
            print(f"No validation data available for {symbol}")

    except Exception as e:
        print(f"Error during validation: {e}")
        print()


def demonstrate_trading_strategies():
    """Demonstrate trading strategies."""
    print("=" * 80)
    print("TRADING STRATEGIES DEMONSTRATION")
    print("=" * 80)

    # Delta-hedged portfolio example
    print("DELTA-HEDGED PORTFOLIO STRATEGY")
    print("-" * 40)

    portfolio = DeltaHedgedPortfolio(initial_capital=100000)

    # Simulate opening a position
    option_price = 5.50
    stock_price = 100.0
    delta = 0.60
    gamma = 0.02
    theta = -0.05
    vega = 0.15

    position = portfolio.open_hedged_position(
        option_price, stock_price, delta, gamma, theta, vega,
        'call', 105, '2024-12-15', quantity=-10  # Sell 10 call contracts
    )

    print(f"Opened hedged position:")
    print(f"  Option contracts: {position['option_quantity']}")
    print(f"  Hedge shares: {position['hedge_shares']}")
    print(f"  Total cost: ${position['total_cost']:.2f}")
    print(f"  Remaining capital: ${portfolio.current_capital:.2f}")
    print()

    # Simulate rebalancing
    new_delta = 0.75
    new_stock_price = 103.0
    rebalance = portfolio.rebalance_hedge(position['id'], new_delta, new_stock_price)

    print(f"Rebalanced hedge:")
    print(f"  Shares traded: {rebalance['shares_traded']}")
    print(f"  Trade cost: ${rebalance['trade_cost']:.2f}")
    print(f"  New delta: {rebalance['new_delta']:.3f}")
    print()

    # Portfolio Greeks
    greeks = portfolio.calculate_portfolio_greeks()
    print(f"Portfolio Greeks:")
    print(f"  Delta: {greeks['portfolio_delta']:.3f}")
    print(f"  Gamma: {greeks['portfolio_gamma']:.3f}")
    print(f"  Theta: {greeks['portfolio_theta']:.3f}")
    print(f"  Vega: {greeks['portfolio_vega']:.3f}")
    print()

    # Options wheel strategy example
    print("OPTIONS WHEEL STRATEGY")
    print("-" * 30)

    wheel = OptionsWheelStrategy(initial_capital=100000, wheel_size=10000)

    # Sell cash-secured puts
    put_trade = wheel.sell_cash_secured_put(
        'AAPL', 95.0, '2024-12-15', 2.50, -0.30, 100.0
    )

    print(f"Sold cash-secured puts:")
    print(f"  Contracts: {put_trade['contracts']}")
    print(f"  Premium received: ${put_trade['premium_received']:.2f}")
    print(f"  Cash secured: ${put_trade['cash_secured']:.2f}")
    print()

    # Simulate assignment
    assignment = wheel.handle_put_assignment(put_trade['id'], 95.0)
    print(f"Put assignment:")
    print(f"  Shares acquired: {assignment['shares_acquired']}")
    print(f"  Total cost: ${assignment['total_cost']:.2f}")
    print(f"  Current holdings: {wheel.stock_holdings}")
    print()

    # Sell covered calls
    call_trade = wheel.sell_covered_call(
        'AAPL', 105.0, '2024-12-15', 3.00, 0.40, 100.0
    )

    print(f"Sold covered calls:")
    print(f"  Contracts: {call_trade['contracts']}")
    print(f"  Premium received: ${call_trade['premium_received']:.2f}")
    print()

    # Performance summary
    wheel_performance = wheel.get_wheel_performance()
    print(f"Wheel Performance:")
    print(f"  Total premium collected: ${wheel_performance['total_premium_collected']:.2f}")
    print(f"  Current capital: ${wheel_performance['current_capital']:.2f}")
    print(f"  Current stock value: ${wheel_performance['current_stock_value']:.2f}")
    print()


def run_backtesting_analysis():
    """Run comprehensive backtesting analysis."""
    print("=" * 80)
    print("BACKTESTING ANALYSIS")
    print("=" * 80)

    # Initialize backtester
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'SPY']
    backtester = OptionBacktester(symbols)

    print("Running comprehensive backtest (this may take several minutes)...")
    print("Testing symbols:", ', '.join(symbols))
    print()

    try:
        # Run comprehensive backtest
        results = backtester.run_comprehensive_backtest(initial_capital=100000)

        # Display summary results
        summary = results['summary']
        print("BACKTEST SUMMARY:")
        print("-" * 20)
        print(f"Symbols tested: {summary['total_symbols_tested']}")
        print(f"Strategies outperformed benchmark: {summary['strategies_outperformed_benchmark']}")
        print()
        print("Average Annual Returns:")
        print(f"  Delta Hedge: {summary['delta_hedge_avg_return']:.2%}")
        print(f"  Wheel Strategy: {summary['wheel_avg_return']:.2%}")
        print(f"  Buy & Hold: {summary['benchmark_avg_return']:.2%}")
        print()
        print("Average Sharpe Ratios:")
        print(f"  Delta Hedge: {summary['delta_hedge_avg_sharpe']:.3f}")
        print(f"  Wheel Strategy: {summary['wheel_avg_sharpe']:.3f}")
        print(f"  Buy & Hold: {summary['benchmark_avg_sharpe']:.3f}")
        print()

        # Save detailed results
        import pickle
        with open('backtest_results.pkl', 'wb') as f:
            pickle.dump(results, f)
        print("Detailed results saved to 'backtest_results.pkl'")

        return results

    except Exception as e:
        print(f"Error during backtesting: {e}")
        return None


def generate_visualizations(backtest_results=None):
    """Generate comprehensive visualizations."""
    print("=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)

    viz = OptionsVisualization()

    # 1. Option pricing validation (if available)
    try:
        market_data = MarketDataProvider()
        validator = PricingValidator(market_data)
        pricing_results = validator.compare_pricing_models('AAPL', save_results=False)

        if not pricing_results.empty:
            print("Creating option pricing comparison plots...")
            viz.plot_option_pricing_comparison(pricing_results, 'option_pricing_comparison.png')

            print("Creating model convergence analysis...")
            convergence_data = validator.analyze_model_convergence('AAPL')
            viz.plot_model_convergence(convergence_data, 'model_convergence.png')

    except Exception as e:
        print(f"Error creating pricing validation plots: {e}")

    # 2. Greeks surface plots
    try:
        print("Creating Greeks surface plots...")
        viz.plot_greeks_surface('AAPL', 'call', 'greeks_surface_call.png')
        viz.plot_greeks_surface('AAPL', 'put', 'greeks_surface_put.png')

    except Exception as e:
        print(f"Error creating Greeks surface plots: {e}")

    # 3. Strategy performance (if backtest results available)
    if backtest_results:
        try:
            print("Creating strategy performance plots...")
            viz.plot_strategy_performance(backtest_results, 'strategy_performance.png')

            print("Creating interactive dashboard...")
            interactive_fig = viz.create_interactive_dashboard(
                backtest_results, 'interactive_dashboard.html'
            )

            print("Generating performance report...")
            report = viz.generate_performance_report(
                backtest_results, 'performance_report.txt'
            )

        except Exception as e:
            print(f"Error creating strategy performance visualizations: {e}")

    print("Visualization generation completed!")
    print()


def main():
    """Main execution function."""
    print("Options Pricing & Trading Strategies Project")
    print("=" * 50)
    print("A comprehensive implementation featuring:")
    print("• Black-Scholes, Binomial Tree, and Monte Carlo pricing models")
    print("• Delta-hedged portfolio and Options Wheel trading strategies")
    print("• 10-year historical backtesting with risk-adjusted returns")
    print("• Comprehensive performance analysis and visualization")
    print()

    # Ask user what they want to run
    print("Select components to run:")
    print("1. Option Pricing Models Demonstration")
    print("2. Market Data Validation")
    print("3. Trading Strategies Demonstration")
    print("4. Backtesting Analysis (takes several minutes)")
    print("5. Generate Visualizations")
    print("6. Run All Components")
    print()

    try:
        choice = input("Enter your choice (1-6): ").strip()

        if choice == '1' or choice == '6':
            demonstrate_option_pricing()

        if choice == '2' or choice == '6':
            validate_against_market_data()

        if choice == '3' or choice == '6':
            demonstrate_trading_strategies()

        backtest_results = None
        if choice == '4' or choice == '6':
            backtest_results = run_backtesting_analysis()

        if choice == '5' or choice == '6':
            # Load backtest results if available
            if backtest_results is None:
                try:
                    import pickle
                    with open('backtest_results.pkl', 'rb') as f:
                        backtest_results = pickle.load(f)
                    print("Loaded existing backtest results")
                except:
                    print("No existing backtest results found")

            generate_visualizations(backtest_results)

        print("=" * 50)
        print("Project execution completed successfully!")
        print()
        print("Generated files:")
        print("• pricing_validation_*.csv - Option pricing validation results")
        print("• backtest_results.pkl - Comprehensive backtest results")
        print("• *.png - Various analysis plots")
        print("• interactive_dashboard.html - Interactive performance dashboard")
        print("• performance_report.txt - Detailed performance report")

    except KeyboardInterrupt:
        print("\nExecution interrupted by user")
    except Exception as e:
        print(f"Error during execution: {e}")


if __name__ == "__main__":
    main()