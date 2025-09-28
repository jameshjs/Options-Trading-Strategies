import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class MarketDataProvider:
    """Fetch and manage market data for options pricing validation."""

    def __init__(self):
        self.data_cache = {}

    def get_stock_data(self, symbol: str, period: str = "2y") -> pd.DataFrame:
        """
        Fetch historical stock data.

        Args:
            symbol: Stock ticker symbol
            period: Data period ('1y', '2y', '5y', '10y', 'max')

        Returns:
            DataFrame with OHLCV data
        """
        if symbol in self.data_cache:
            return self.data_cache[symbol]

        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period)
            self.data_cache[symbol] = data
            return data
        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
            return pd.DataFrame()

    def get_current_price(self, symbol: str) -> float:
        """Get current stock price."""
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            return info.get('currentPrice', info.get('regularMarketPrice', 0))
        except:
            data = self.get_stock_data(symbol, period="5d")
            if not data.empty:
                return data['Close'].iloc[-1]
            return 0

    def calculate_historical_volatility(self, symbol: str, window: int = 252) -> float:
        """
        Calculate historical volatility (annualized).

        Args:
            symbol: Stock ticker symbol
            window: Number of days for volatility calculation

        Returns:
            Annualized volatility
        """
        data = self.get_stock_data(symbol)
        if data.empty:
            return 0

        returns = np.log(data['Close'] / data['Close'].shift(1)).dropna()
        if len(returns) < window:
            volatility = returns.std() * np.sqrt(252)
        else:
            volatility = returns.tail(window).std() * np.sqrt(252)

        return volatility

    def get_risk_free_rate(self) -> float:
        """
        Get current risk-free rate (10-year Treasury yield approximation).

        Returns:
            Risk-free rate as decimal
        """
        try:
            treasury = yf.Ticker("^TNX")
            data = treasury.history(period="5d")
            if not data.empty:
                return data['Close'].iloc[-1] / 100
        except:
            pass
        return 0.02  # Default 2% if unable to fetch

    def simulate_option_chain(self, symbol: str, expiry_days: List[int] = [30, 60, 90],
                            strike_range: float = 0.2) -> pd.DataFrame:
        """
        Simulate option chain data for validation.

        Args:
            symbol: Stock ticker symbol
            expiry_days: List of days to expiration
            strike_range: Range of strikes around current price (±20%)

        Returns:
            DataFrame with simulated option data
        """
        current_price = self.get_current_price(symbol)
        volatility = self.calculate_historical_volatility(symbol)
        risk_free_rate = self.get_risk_free_rate()

        if current_price == 0:
            return pd.DataFrame()

        option_data = []

        for days in expiry_days:
            T = days / 365.0

            # Generate strikes around current price
            strikes = np.arange(
                current_price * (1 - strike_range),
                current_price * (1 + strike_range),
                current_price * 0.05  # 5% intervals
            )

            for strike in strikes:
                # Add some noise to simulate market conditions
                vol_noise = np.random.normal(0, 0.02)  # ±2% volatility noise
                market_vol = max(0.05, volatility + vol_noise)

                option_data.append({
                    'symbol': symbol,
                    'strike': round(strike, 2),
                    'expiry_days': days,
                    'time_to_expiry': T,
                    'underlying_price': current_price,
                    'volatility': market_vol,
                    'risk_free_rate': risk_free_rate,
                    'option_type': 'call'
                })

                option_data.append({
                    'symbol': symbol,
                    'strike': round(strike, 2),
                    'expiry_days': days,
                    'time_to_expiry': T,
                    'underlying_price': current_price,
                    'volatility': market_vol,
                    'risk_free_rate': risk_free_rate,
                    'option_type': 'put'
                })

        return pd.DataFrame(option_data)


class PricingValidator:
    """Validate option pricing models against simulated market data."""

    def __init__(self, market_data_provider: MarketDataProvider):
        self.market_data = market_data_provider

    def compare_pricing_models(self, symbol: str, save_results: bool = True) -> pd.DataFrame:
        """
        Compare Black-Scholes, Binomial, and Monte Carlo pricing models.

        Args:
            symbol: Stock ticker symbol
            save_results: Whether to save results to CSV

        Returns:
            DataFrame with pricing comparison
        """
        from option_pricing import BlackScholes, BinomialTree, MonteCarlo

        option_chain = self.market_data.simulate_option_chain(symbol)
        if option_chain.empty:
            return pd.DataFrame()

        results = []

        for _, row in option_chain.iterrows():
            S = row['underlying_price']
            K = row['strike']
            T = row['time_to_expiry']
            r = row['risk_free_rate']
            sigma = row['volatility']
            option_type = row['option_type']

            # Black-Scholes pricing
            if option_type == 'call':
                bs_price = BlackScholes.call_price(S, K, T, r, sigma)
            else:
                bs_price = BlackScholes.put_price(S, K, T, r, sigma)

            # Binomial tree pricing (100 steps)
            binomial_price = BinomialTree.price_option(S, K, T, r, sigma, 100, option_type)

            # Monte Carlo pricing (50,000 simulations)
            mc_price, mc_std_error = MonteCarlo.price_european_option(
                S, K, T, r, sigma, 50000, option_type, random_seed=42
            )

            # Calculate Greeks
            delta = BlackScholes.delta(S, K, T, r, sigma, option_type)
            gamma = BlackScholes.gamma(S, K, T, r, sigma)
            theta = BlackScholes.theta(S, K, T, r, sigma, option_type)
            vega = BlackScholes.vega(S, K, T, r, sigma)

            results.append({
                'symbol': symbol,
                'option_type': option_type,
                'strike': K,
                'expiry_days': row['expiry_days'],
                'underlying_price': S,
                'volatility': sigma,
                'risk_free_rate': r,
                'bs_price': bs_price,
                'binomial_price': binomial_price,
                'mc_price': mc_price,
                'mc_std_error': mc_std_error,
                'bs_binomial_diff': abs(bs_price - binomial_price),
                'bs_mc_diff': abs(bs_price - mc_price),
                'delta': delta,
                'gamma': gamma,
                'theta': theta,
                'vega': vega,
                'moneyness': S / K
            })

        results_df = pd.DataFrame(results)

        if save_results:
            filename = f"pricing_validation_{symbol}_{datetime.now().strftime('%Y%m%d')}.csv"
            results_df.to_csv(filename, index=False)
            print(f"Pricing validation results saved to {filename}")

        return results_df

    def calculate_pricing_accuracy(self, results_df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate pricing accuracy metrics.

        Args:
            results_df: DataFrame from compare_pricing_models

        Returns:
            Dictionary with accuracy metrics
        """
        if results_df.empty:
            return {}

        metrics = {
            'avg_bs_binomial_diff': results_df['bs_binomial_diff'].mean(),
            'max_bs_binomial_diff': results_df['bs_binomial_diff'].max(),
            'avg_bs_mc_diff': results_df['bs_mc_diff'].mean(),
            'max_bs_mc_diff': results_df['bs_mc_diff'].max(),
            'avg_mc_std_error': results_df['mc_std_error'].mean(),
            'total_options_priced': len(results_df)
        }

        return metrics

    def analyze_model_convergence(self, symbol: str, option_type: str = 'call',
                                moneyness: float = 1.0, expiry_days: int = 30) -> pd.DataFrame:
        """
        Analyze convergence of binomial tree and Monte Carlo models.

        Args:
            symbol: Stock ticker symbol
            option_type: 'call' or 'put'
            moneyness: S/K ratio
            expiry_days: Days to expiration

        Returns:
            DataFrame with convergence analysis
        """
        from option_pricing import BlackScholes, BinomialTree, MonteCarlo

        # Get market parameters
        S = self.market_data.get_current_price(symbol)
        K = S / moneyness
        T = expiry_days / 365.0
        r = self.market_data.get_risk_free_rate()
        sigma = self.market_data.calculate_historical_volatility(symbol)

        # Black-Scholes benchmark
        if option_type == 'call':
            bs_price = BlackScholes.call_price(S, K, T, r, sigma)
        else:
            bs_price = BlackScholes.put_price(S, K, T, r, sigma)

        convergence_data = []

        # Binomial tree convergence
        steps_range = range(10, 201, 10)
        for steps in steps_range:
            binomial_price = BinomialTree.price_option(S, K, T, r, sigma, steps, option_type)
            convergence_data.append({
                'model': 'Binomial',
                'parameter': steps,
                'price': binomial_price,
                'error_vs_bs': abs(binomial_price - bs_price),
                'bs_price': bs_price
            })

        # Monte Carlo convergence
        simulations_range = range(1000, 101000, 5000)
        for sims in simulations_range:
            mc_price, mc_std_error = MonteCarlo.price_european_option(
                S, K, T, r, sigma, sims, option_type, random_seed=42
            )
            convergence_data.append({
                'model': 'Monte Carlo',
                'parameter': sims,
                'price': mc_price,
                'error_vs_bs': abs(mc_price - bs_price),
                'std_error': mc_std_error,
                'bs_price': bs_price
            })

        return pd.DataFrame(convergence_data)