import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from market_data import MarketDataProvider
from option_pricing import BlackScholes
from trading_strategies import DeltaHedgedPortfolio, OptionsWheelStrategy


class OptionBacktester:
    """
    Comprehensive backtesting framework for options trading strategies
    using historical data spanning 10 years.
    """

    def __init__(self, symbols: List[str] = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'SPY']):
        self.symbols = symbols
        self.market_data = MarketDataProvider()
        self.backtest_results = {}
        self.benchmark_data = {}

    def prepare_historical_data(self, symbol: str, period: str = "10y") -> pd.DataFrame:
        """
        Prepare historical data for backtesting.

        Args:
            symbol: Stock ticker symbol
            period: Historical period ('10y', '5y', '2y')

        Returns:
            DataFrame with enhanced historical data
        """
        # Get historical price data
        data = self.market_data.get_stock_data(symbol, period)
        if data.empty:
            return pd.DataFrame()

        # Calculate returns and volatility
        data['Returns'] = data['Close'].pct_change()
        data['LogReturns'] = np.log(data['Close'] / data['Close'].shift(1))

        # Calculate rolling volatility (30-day)
        data['Volatility_30d'] = data['LogReturns'].rolling(30).std() * np.sqrt(252)

        # Calculate rolling volatility (60-day)
        data['Volatility_60d'] = data['LogReturns'].rolling(60).std() * np.sqrt(252)

        # Fill initial NaN values with overall historical volatility
        overall_vol = data['LogReturns'].std() * np.sqrt(252)
        data['Volatility_30d'].fillna(overall_vol, inplace=True)
        data['Volatility_60d'].fillna(overall_vol, inplace=True)

        # Add technical indicators
        data['SMA_20'] = data['Close'].rolling(20).mean()
        data['SMA_50'] = data['Close'].rolling(50).mean()
        data['RSI'] = self.calculate_rsi(data['Close'])

        # Add market regime indicators
        data['VIX_Regime'] = self.classify_volatility_regime(data['Volatility_30d'])
        data['Trend'] = np.where(data['Close'] > data['SMA_50'], 'Uptrend', 'Downtrend')

        return data.dropna()

    def calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate RSI (Relative Strength Index)."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def classify_volatility_regime(self, volatility: pd.Series) -> pd.Series:
        """Classify volatility into regimes."""
        vol_25th = volatility.quantile(0.25)
        vol_75th = volatility.quantile(0.75)

        return np.where(volatility <= vol_25th, 'Low_Vol',
                       np.where(volatility >= vol_75th, 'High_Vol', 'Normal_Vol'))

    def generate_option_signals(self, data: pd.DataFrame, strategy_type: str) -> pd.DataFrame:
        """
        Generate trading signals for option strategies.

        Args:
            data: Historical data with indicators
            strategy_type: 'delta_hedge' or 'wheel'

        Returns:
            DataFrame with trading signals
        """
        signals = data.copy()

        if strategy_type == 'delta_hedge':
            # Delta hedge signals: sell options in high volatility, low RSI conditions
            signals['Signal'] = np.where(
                (signals['VIX_Regime'] == 'High_Vol') & (signals['RSI'] < 30), 'SELL_PUT',
                np.where(
                    (signals['VIX_Regime'] == 'High_Vol') & (signals['RSI'] > 70), 'SELL_CALL',
                    'HOLD'
                )
            )

        elif strategy_type == 'wheel':
            # Wheel strategy signals: sell puts in downtrends, calls when assigned
            signals['Signal'] = np.where(
                (signals['Trend'] == 'Downtrend') & (signals['RSI'] < 40) & (signals['VIX_Regime'] != 'Low_Vol'),
                'SELL_PUT',
                np.where(
                    (signals['Trend'] == 'Uptrend') & (signals['RSI'] > 60),
                    'SELL_CALL',
                    'HOLD'
                )
            )

        return signals

    def backtest_delta_hedge_strategy(self, symbol: str, initial_capital: float = 100000) -> Dict:
        """
        Backtest delta-hedged portfolio strategy.

        Args:
            symbol: Stock ticker symbol
            initial_capital: Starting capital

        Returns:
            Backtesting results
        """
        print(f"Backtesting delta-hedge strategy for {symbol}...")

        # Prepare data
        data = self.prepare_historical_data(symbol)
        if data.empty:
            return {'error': f'No data available for {symbol}'}

        signals = self.generate_option_signals(data, 'delta_hedge')
        portfolio = DeltaHedgedPortfolio(initial_capital)

        # Risk-free rate (approximate)
        risk_free_rate = 0.02

        # Track performance
        portfolio_values = []
        trade_dates = []
        current_positions = {}

        for date, row in signals.iterrows():
            if row['Signal'] in ['SELL_PUT', 'SELL_CALL']:
                # Calculate option parameters
                S = row['Close']
                volatility = row['Volatility_30d']

                # Generate strike prices (5% OTM)
                if row['Signal'] == 'SELL_PUT':
                    K = S * 0.95  # Put strike 5% below current price
                    option_type = 'put'
                else:
                    K = S * 1.05  # Call strike 5% above current price
                    option_type = 'call'

                # Time to expiration (30 days)
                T = 30 / 365.0

                # Calculate option price and Greeks
                if option_type == 'call':
                    option_price = BlackScholes.call_price(S, K, T, risk_free_rate, volatility)
                else:
                    option_price = BlackScholes.put_price(S, K, T, risk_free_rate, volatility)

                delta = BlackScholes.delta(S, K, T, risk_free_rate, volatility, option_type)
                gamma = BlackScholes.gamma(S, K, T, risk_free_rate, volatility)
                theta = BlackScholes.theta(S, K, T, risk_free_rate, volatility, option_type)
                vega = BlackScholes.vega(S, K, T, risk_free_rate, volatility)

                # Open position if we have capital
                if portfolio.current_capital > S * 100:  # Minimum for 1 contract hedge
                    expiry_date = date + timedelta(days=30)
                    position = portfolio.open_hedged_position(
                        option_price, S, delta, gamma, theta, vega,
                        option_type, K, expiry_date.strftime('%Y-%m-%d')
                    )

                    if position:
                        current_positions[position['id']] = {
                            'expiry': expiry_date,
                            'last_rebalance': date
                        }

            # Rebalance existing positions (weekly)
            for pos_id, pos_info in list(current_positions.items()):
                position = next((p for p in portfolio.positions if p['id'] == pos_id), None)
                if position and position['status'] == 'open':
                    # Check if position expired
                    if date >= pos_info['expiry']:
                        # Close expired position
                        S_current = row['Close']
                        vol_current = row['Volatility_30d']
                        T_remaining = 0.001  # Almost expired

                        if position['option_type'] == 'call':
                            current_option_price = max(0, S_current - position['strike'])
                        else:
                            current_option_price = max(0, position['strike'] - S_current)

                        portfolio.close_position(pos_id, current_option_price, S_current)
                        del current_positions[pos_id]

                    # Rebalance weekly
                    elif (date - pos_info['last_rebalance']).days >= 7:
                        S_current = row['Close']
                        vol_current = row['Volatility_30d']
                        T_remaining = (pos_info['expiry'] - date).days / 365.0

                        if T_remaining > 0:
                            new_delta = BlackScholes.delta(
                                S_current, position['strike'], T_remaining,
                                risk_free_rate, vol_current, position['option_type']
                            )
                            portfolio.rebalance_hedge(pos_id, new_delta, S_current)
                            current_positions[pos_id]['last_rebalance'] = date

            # Track portfolio value
            portfolio_value = portfolio.current_capital
            # Add value of open positions
            for position in portfolio.positions:
                if position['status'] == 'open':
                    portfolio_value += position['hedge_shares'] * row['Close']

            portfolio_values.append(portfolio_value)
            trade_dates.append(date)

        # Calculate performance metrics
        portfolio_df = pd.DataFrame({
            'Date': trade_dates,
            'Portfolio_Value': portfolio_values
        }).set_index('Date')

        portfolio_df['Returns'] = portfolio_df['Portfolio_Value'].pct_change()
        portfolio_df['Cumulative_Returns'] = (1 + portfolio_df['Returns']).cumprod() - 1

        # Calculate benchmark (buy and hold)
        benchmark_returns = data['Returns'].reindex(portfolio_df.index, method='nearest')
        benchmark_cumulative = (1 + benchmark_returns).cumprod() - 1

        # Performance metrics
        total_return = (portfolio_df['Portfolio_Value'].iloc[-1] - initial_capital) / initial_capital
        annual_return = (1 + total_return) ** (252 / len(portfolio_df)) - 1
        volatility = portfolio_df['Returns'].std() * np.sqrt(252)
        sharpe_ratio = (annual_return - risk_free_rate) / volatility if volatility > 0 else 0

        max_dd = self.calculate_max_drawdown(portfolio_df['Portfolio_Value'])

        return {
            'symbol': symbol,
            'strategy': 'delta_hedge',
            'total_return': total_return,
            'annual_return': annual_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_dd,
            'final_capital': portfolio_df['Portfolio_Value'].iloc[-1],
            'portfolio_history': portfolio_df,
            'benchmark_returns': benchmark_cumulative,
            'portfolio_summary': portfolio.get_performance_summary(),
            'total_trades': len(portfolio.trade_history)
        }

    def backtest_wheel_strategy(self, symbol: str, initial_capital: float = 100000) -> Dict:
        """
        Backtest options wheel strategy.

        Args:
            symbol: Stock ticker symbol
            initial_capital: Starting capital

        Returns:
            Backtesting results
        """
        print(f"Backtesting wheel strategy for {symbol}...")

        # Prepare data
        data = self.prepare_historical_data(symbol)
        if data.empty:
            return {'error': f'No data available for {symbol}'}

        signals = self.generate_option_signals(data, 'wheel')
        wheel = OptionsWheelStrategy(initial_capital, wheel_size=10000)

        # Risk-free rate
        risk_free_rate = 0.02

        # Track performance
        portfolio_values = []
        trade_dates = []
        current_options = {}

        for date, row in signals.iterrows():
            S = row['Close']
            volatility = row['Volatility_30d']

            # Handle option expirations and assignments
            for pos_id, expiry_date in list(current_options.items()):
                if date >= expiry_date:
                    position = next((p for p in wheel.positions if p['id'] == pos_id), None)
                    if position and position['status'] == 'open':
                        # Simulate assignment/expiration
                        if position['type'] == 'cash_secured_put':
                            if S <= position['strike']:  # ITM put - assignment
                                wheel.handle_put_assignment(pos_id, position['strike'])
                            # Else expires worthless
                        elif position['type'] == 'covered_call':
                            if S >= position['strike']:  # ITM call - assignment
                                wheel.handle_call_assignment(pos_id, position['strike'])
                            # Else expires worthless

                    del current_options[pos_id]

            # Generate new trades based on signals
            if row['Signal'] == 'SELL_PUT' and symbol not in wheel.stock_holdings:
                # Sell cash-secured puts
                K = S * 0.95  # 5% OTM put
                T = 30 / 365.0
                put_price = BlackScholes.put_price(S, K, T, risk_free_rate, volatility)
                delta = BlackScholes.delta(S, K, T, risk_free_rate, volatility, 'put')

                expiry_date = date + timedelta(days=30)
                position = wheel.sell_cash_secured_put(
                    symbol, K, expiry_date.strftime('%Y-%m-%d'), put_price, delta, S
                )

                if 'id' in position:
                    current_options[position['id']] = expiry_date

            elif row['Signal'] == 'SELL_CALL' and symbol in wheel.stock_holdings:
                # Sell covered calls on owned stock
                K = S * 1.05  # 5% OTM call
                T = 30 / 365.0
                call_price = BlackScholes.call_price(S, K, T, risk_free_rate, volatility)
                delta = BlackScholes.delta(S, K, T, risk_free_rate, volatility, 'call')

                expiry_date = date + timedelta(days=30)
                position = wheel.sell_covered_call(
                    symbol, K, expiry_date.strftime('%Y-%m-%d'), call_price, delta, S
                )

                if 'id' in position:
                    current_options[position['id']] = expiry_date

            # Calculate portfolio value
            portfolio_value = wheel.current_capital

            # Add stock holdings value
            for sym, holding in wheel.stock_holdings.items():
                portfolio_value += holding['shares'] * S  # Use current price

            portfolio_values.append(portfolio_value)
            trade_dates.append(date)

        # Calculate performance metrics
        portfolio_df = pd.DataFrame({
            'Date': trade_dates,
            'Portfolio_Value': portfolio_values
        }).set_index('Date')

        portfolio_df['Returns'] = portfolio_df['Portfolio_Value'].pct_change()
        portfolio_df['Cumulative_Returns'] = (1 + portfolio_df['Returns']).cumprod() - 1

        # Calculate benchmark
        benchmark_returns = data['Returns'].reindex(portfolio_df.index, method='nearest')
        benchmark_cumulative = (1 + benchmark_returns).cumprod() - 1

        # Performance metrics
        total_return = (portfolio_df['Portfolio_Value'].iloc[-1] - initial_capital) / initial_capital
        annual_return = (1 + total_return) ** (252 / len(portfolio_df)) - 1
        volatility = portfolio_df['Returns'].std() * np.sqrt(252)
        sharpe_ratio = (annual_return - risk_free_rate) / volatility if volatility > 0 else 0

        max_dd = self.calculate_max_drawdown(portfolio_df['Portfolio_Value'])

        return {
            'symbol': symbol,
            'strategy': 'wheel',
            'total_return': total_return,
            'annual_return': annual_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_dd,
            'final_capital': portfolio_df['Portfolio_Value'].iloc[-1],
            'portfolio_history': portfolio_df,
            'benchmark_returns': benchmark_cumulative,
            'wheel_summary': wheel.get_wheel_performance(),
            'total_trades': len(wheel.trade_history)
        }

    def calculate_max_drawdown(self, portfolio_values: pd.Series) -> float:
        """Calculate maximum drawdown."""
        rolling_max = portfolio_values.expanding().max()
        drawdown = (portfolio_values - rolling_max) / rolling_max
        return drawdown.min()

    def run_comprehensive_backtest(self, initial_capital: float = 100000) -> Dict:
        """
        Run comprehensive backtest across all symbols and strategies.

        Args:
            initial_capital: Starting capital for each test

        Returns:
            Comprehensive results dictionary
        """
        print("Running comprehensive backtest across multiple symbols and strategies...")

        all_results = {
            'delta_hedge': {},
            'wheel': {},
            'summary': {}
        }

        # Backtest delta hedge strategy
        for symbol in self.symbols:
            try:
                result = self.backtest_delta_hedge_strategy(symbol, initial_capital)
                if 'error' not in result:
                    all_results['delta_hedge'][symbol] = result
            except Exception as e:
                print(f"Error backtesting delta hedge for {symbol}: {e}")

        # Backtest wheel strategy
        for symbol in self.symbols:
            try:
                result = self.backtest_wheel_strategy(symbol, initial_capital)
                if 'error' not in result:
                    all_results['wheel'][symbol] = result
            except Exception as e:
                print(f"Error backtesting wheel for {symbol}: {e}")

        # Calculate benchmark performance
        benchmark_results = {}
        for symbol in self.symbols:
            try:
                data = self.prepare_historical_data(symbol)
                if not data.empty:
                    total_return = (data['Close'].iloc[-1] - data['Close'].iloc[0]) / data['Close'].iloc[0]
                    annual_return = (1 + total_return) ** (252 / len(data)) - 1
                    volatility = data['Returns'].std() * np.sqrt(252)
                    sharpe = (annual_return - 0.02) / volatility if volatility > 0 else 0
                    max_dd = self.calculate_max_drawdown(data['Close'])

                    benchmark_results[symbol] = {
                        'total_return': total_return,
                        'annual_return': annual_return,
                        'volatility': volatility,
                        'sharpe_ratio': sharpe,
                        'max_drawdown': max_dd
                    }
            except Exception as e:
                print(f"Error calculating benchmark for {symbol}: {e}")

        all_results['benchmark'] = benchmark_results

        # Generate summary statistics
        all_results['summary'] = self.generate_summary_statistics(all_results)

        return all_results

    def generate_summary_statistics(self, results: Dict) -> Dict:
        """Generate summary statistics across all backtests."""
        summary = {
            'delta_hedge_avg_return': 0,
            'delta_hedge_avg_sharpe': 0,
            'wheel_avg_return': 0,
            'wheel_avg_sharpe': 0,
            'benchmark_avg_return': 0,
            'benchmark_avg_sharpe': 0,
            'strategies_outperformed_benchmark': 0,
            'total_symbols_tested': len(self.symbols)
        }

        # Delta hedge summary
        if results['delta_hedge']:
            dh_returns = [r['annual_return'] for r in results['delta_hedge'].values()]
            dh_sharpes = [r['sharpe_ratio'] for r in results['delta_hedge'].values()]
            summary['delta_hedge_avg_return'] = np.mean(dh_returns)
            summary['delta_hedge_avg_sharpe'] = np.mean(dh_sharpes)

        # Wheel strategy summary
        if results['wheel']:
            wheel_returns = [r['annual_return'] for r in results['wheel'].values()]
            wheel_sharpes = [r['sharpe_ratio'] for r in results['wheel'].values()]
            summary['wheel_avg_return'] = np.mean(wheel_returns)
            summary['wheel_avg_sharpe'] = np.mean(wheel_sharpes)

        # Benchmark summary
        if results['benchmark']:
            bench_returns = [r['annual_return'] for r in results['benchmark'].values()]
            bench_sharpes = [r['sharpe_ratio'] for r in results['benchmark'].values()]
            summary['benchmark_avg_return'] = np.mean(bench_returns)
            summary['benchmark_avg_sharpe'] = np.mean(bench_sharpes)

        # Count outperformance
        outperformed = 0
        for symbol in self.symbols:
            bench_return = results['benchmark'].get(symbol, {}).get('annual_return', 0)
            dh_return = results['delta_hedge'].get(symbol, {}).get('annual_return', 0)
            wheel_return = results['wheel'].get(symbol, {}).get('annual_return', 0)

            if dh_return > bench_return or wheel_return > bench_return:
                outperformed += 1

        summary['strategies_outperformed_benchmark'] = outperformed

        return summary