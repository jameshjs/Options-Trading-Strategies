import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class DeltaHedgedPortfolio:
    """
    Implementation of delta-hedged option portfolio strategy.

    This strategy involves selling options and hedging the delta exposure
    by holding the underlying stock to create a market-neutral position.
    """

    def __init__(self, initial_capital: float = 100000):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.positions = []
        self.trade_history = []
        self.portfolio_history = []

    def calculate_hedge_ratio(self, delta: float, option_quantity: int) -> int:
        """
        Calculate the number of shares needed to hedge delta exposure.

        Args:
            delta: Option delta
            option_quantity: Number of option contracts (negative for short)

        Returns:
            Number of shares to buy/sell for hedging
        """
        return int(option_quantity * delta * 100)  # 100 shares per contract

    def open_hedged_position(self, option_price: float, stock_price: float, delta: float,
                           gamma: float, theta: float, vega: float, option_type: str,
                           strike: float, expiry: str, quantity: int = -1) -> Dict:
        """
        Open a new delta-hedged position.

        Args:
            option_price: Option premium
            stock_price: Current stock price
            delta: Option delta
            gamma: Option gamma
            theta: Option theta
            vega: Option vega
            option_type: 'call' or 'put'
            strike: Strike price
            expiry: Expiration date
            quantity: Number of contracts (negative for short)

        Returns:
            Position details
        """
        # Calculate hedge ratio
        hedge_shares = self.calculate_hedge_ratio(delta, quantity)

        # Calculate trade costs
        option_premium = option_price * abs(quantity) * 100  # 100 shares per contract
        stock_cost = stock_price * abs(hedge_shares)
        total_cost = option_premium + stock_cost

        if quantity < 0:  # Selling options
            option_premium *= -1  # Receive premium
            hedge_shares *= -1   # Buy shares to hedge short option delta

        # Create position
        position = {
            'id': len(self.positions),
            'entry_date': datetime.now(),
            'option_type': option_type,
            'strike': strike,
            'expiry': expiry,
            'option_quantity': quantity,
            'option_entry_price': option_price,
            'stock_entry_price': stock_price,
            'hedge_shares': hedge_shares,
            'delta': delta,
            'gamma': gamma,
            'theta': theta,
            'vega': vega,
            'total_cost': total_cost,
            'status': 'open'
        }

        self.positions.append(position)
        self.current_capital -= total_cost

        # Record trade
        self.trade_history.append({
            'date': datetime.now(),
            'action': 'open_hedge',
            'position_id': position['id'],
            'option_premium': option_premium,
            'stock_cost': stock_cost,
            'total_cost': total_cost
        })

        return position

    def rebalance_hedge(self, position_id: int, new_delta: float, current_stock_price: float) -> Dict:
        """
        Rebalance hedge ratio when delta changes significantly.

        Args:
            position_id: Position identifier
            new_delta: Updated option delta
            current_stock_price: Current stock price

        Returns:
            Rebalancing details
        """
        position = next((p for p in self.positions if p['id'] == position_id), None)
        if not position or position['status'] != 'open':
            return {}

        # Calculate new hedge ratio
        new_hedge_shares = self.calculate_hedge_ratio(new_delta, position['option_quantity'])
        current_hedge_shares = position['hedge_shares']

        # Calculate adjustment needed
        shares_to_trade = new_hedge_shares - current_hedge_shares
        trade_cost = shares_to_trade * current_stock_price

        # Update position
        position['hedge_shares'] = new_hedge_shares
        position['delta'] = new_delta
        self.current_capital -= trade_cost

        # Record rebalancing trade
        rebalance_details = {
            'date': datetime.now(),
            'action': 'rebalance',
            'position_id': position_id,
            'shares_traded': shares_to_trade,
            'stock_price': current_stock_price,
            'trade_cost': trade_cost,
            'new_delta': new_delta
        }

        self.trade_history.append(rebalance_details)
        return rebalance_details

    def close_position(self, position_id: int, option_price: float, stock_price: float) -> Dict:
        """
        Close a hedged position.

        Args:
            position_id: Position identifier
            option_price: Current option price
            stock_price: Current stock price

        Returns:
            Closing details with P&L
        """
        position = next((p for p in self.positions if p['id'] == position_id), None)
        if not position or position['status'] != 'open':
            return {}

        # Calculate closing values
        option_value = option_price * abs(position['option_quantity']) * 100
        stock_value = stock_price * abs(position['hedge_shares'])

        if position['option_quantity'] < 0:  # Was short options
            option_pnl = (position['option_entry_price'] - option_price) * abs(position['option_quantity']) * 100
        else:  # Was long options
            option_pnl = (option_price - position['option_entry_price']) * abs(position['option_quantity']) * 100

        stock_pnl = (stock_price - position['stock_entry_price']) * position['hedge_shares']
        total_pnl = option_pnl + stock_pnl

        # Update capital
        self.current_capital += option_value + stock_value
        position['status'] = 'closed'
        position['exit_date'] = datetime.now()
        position['option_exit_price'] = option_price
        position['stock_exit_price'] = stock_price
        position['total_pnl'] = total_pnl

        # Record closing trade
        close_details = {
            'date': datetime.now(),
            'action': 'close',
            'position_id': position_id,
            'option_pnl': option_pnl,
            'stock_pnl': stock_pnl,
            'total_pnl': total_pnl,
            'option_value': option_value,
            'stock_value': stock_value
        }

        self.trade_history.append(close_details)
        return close_details

    def calculate_portfolio_greeks(self) -> Dict[str, float]:
        """Calculate total portfolio Greeks."""
        total_delta = sum(pos['delta'] * pos['option_quantity'] for pos in self.positions if pos['status'] == 'open')
        total_gamma = sum(pos['gamma'] * pos['option_quantity'] for pos in self.positions if pos['status'] == 'open')
        total_theta = sum(pos['theta'] * pos['option_quantity'] for pos in self.positions if pos['status'] == 'open')
        total_vega = sum(pos['vega'] * pos['option_quantity'] for pos in self.positions if pos['status'] == 'open')

        return {
            'portfolio_delta': total_delta,
            'portfolio_gamma': total_gamma,
            'portfolio_theta': total_theta,
            'portfolio_vega': total_vega
        }

    def get_performance_summary(self) -> Dict:
        """Get portfolio performance summary."""
        closed_positions = [p for p in self.positions if p['status'] == 'closed']

        if not closed_positions:
            return {'message': 'No closed positions yet'}

        total_pnl = sum(pos['total_pnl'] for pos in closed_positions)
        total_return = (self.current_capital - self.initial_capital) / self.initial_capital

        winning_trades = [p for p in closed_positions if p['total_pnl'] > 0]
        losing_trades = [p for p in closed_positions if p['total_pnl'] < 0]

        win_rate = len(winning_trades) / len(closed_positions) if closed_positions else 0
        avg_win = np.mean([p['total_pnl'] for p in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([p['total_pnl'] for p in losing_trades]) if losing_trades else 0

        return {
            'total_trades': len(closed_positions),
            'total_pnl': total_pnl,
            'total_return_pct': total_return * 100,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': abs(avg_win / avg_loss) if avg_loss != 0 else np.inf,
            'current_capital': self.current_capital
        }


class OptionsWheelStrategy:
    """
    Implementation of the Options Wheel strategy.

    The wheel strategy involves:
    1. Selling cash-secured puts (CSP) to collect premium
    2. If assigned, sell covered calls on the acquired stock
    3. If calls are assigned, start over with puts
    """

    def __init__(self, initial_capital: float = 100000, wheel_size: float = 5000):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.wheel_size = wheel_size  # Capital allocated per wheel
        self.positions = []
        self.stock_holdings = {}
        self.trade_history = []
        self.performance_history = []

    def calculate_max_contracts(self, strike_price: float, strategy_type: str) -> int:
        """
        Calculate maximum number of contracts for a strategy.

        Args:
            strike_price: Option strike price
            strategy_type: 'csp' (cash-secured put) or 'cc' (covered call)

        Returns:
            Maximum number of contracts
        """
        if strategy_type == 'csp':
            # Cash-secured puts require cash equal to strike * 100 per contract
            return int(self.wheel_size / (strike_price * 100))
        elif strategy_type == 'cc':
            # Covered calls require owning 100 shares per contract
            return int(self.wheel_size / (strike_price * 100))
        return 0

    def sell_cash_secured_put(self, symbol: str, strike: float, expiry: str,
                            premium: float, delta: float, current_price: float) -> Dict:
        """
        Sell cash-secured puts to initiate wheel strategy.

        Args:
            symbol: Stock symbol
            strike: Put strike price
            expiry: Expiration date
            premium: Put premium received
            delta: Put delta
            current_price: Current stock price

        Returns:
            Trade details
        """
        max_contracts = self.calculate_max_contracts(strike, 'csp')
        if max_contracts == 0:
            return {'error': 'Insufficient capital for cash-secured puts'}

        # Use conservative position sizing (50% of max)
        contracts = max(1, max_contracts // 2)

        # Calculate cash requirement and premium received
        cash_requirement = strike * contracts * 100
        premium_received = premium * contracts * 100

        if cash_requirement > self.current_capital:
            return {'error': 'Insufficient capital'}

        # Create position
        position = {
            'id': len(self.positions),
            'symbol': symbol,
            'type': 'cash_secured_put',
            'entry_date': datetime.now(),
            'expiry': expiry,
            'strike': strike,
            'contracts': contracts,
            'premium_received': premium_received,
            'cash_secured': cash_requirement,
            'delta': delta,
            'entry_stock_price': current_price,
            'status': 'open'
        }

        self.positions.append(position)
        self.current_capital -= cash_requirement  # Reserve cash
        self.current_capital += premium_received  # Receive premium

        # Record trade
        self.trade_history.append({
            'date': datetime.now(),
            'action': 'sell_csp',
            'symbol': symbol,
            'contracts': contracts,
            'strike': strike,
            'premium_received': premium_received,
            'position_id': position['id']
        })

        return position

    def handle_put_assignment(self, position_id: int, assignment_price: float) -> Dict:
        """
        Handle assignment of cash-secured puts.

        Args:
            position_id: Position identifier
            assignment_price: Price at which puts were assigned

        Returns:
            Assignment details
        """
        position = next((p for p in self.positions if p['id'] == position_id), None)
        if not position or position['type'] != 'cash_secured_put':
            return {'error': 'Invalid position for assignment'}

        symbol = position['symbol']
        contracts = position['contracts']
        shares_acquired = contracts * 100
        total_cost = assignment_price * shares_acquired

        # Add stock to holdings
        if symbol not in self.stock_holdings:
            self.stock_holdings[symbol] = {
                'shares': 0,
                'avg_cost': 0,
                'total_cost': 0
            }

        # Update stock holdings with cost basis
        holding = self.stock_holdings[symbol]
        new_total_shares = holding['shares'] + shares_acquired
        new_total_cost = holding['total_cost'] + total_cost

        holding['shares'] = new_total_shares
        holding['total_cost'] = new_total_cost
        holding['avg_cost'] = new_total_cost / new_total_shares

        # Close put position
        position['status'] = 'assigned'
        position['assignment_price'] = assignment_price
        position['assignment_date'] = datetime.now()

        # Return reserved cash (since we now own stock)
        self.current_capital += position['cash_secured']

        # Record assignment
        assignment_details = {
            'date': datetime.now(),
            'action': 'put_assignment',
            'symbol': symbol,
            'shares_acquired': shares_acquired,
            'assignment_price': assignment_price,
            'total_cost': total_cost,
            'position_id': position_id
        }

        self.trade_history.append(assignment_details)
        return assignment_details

    def sell_covered_call(self, symbol: str, strike: float, expiry: str,
                         premium: float, delta: float, current_price: float) -> Dict:
        """
        Sell covered calls on owned stock.

        Args:
            symbol: Stock symbol
            strike: Call strike price
            expiry: Expiration date
            premium: Call premium received
            delta: Call delta
            current_price: Current stock price

        Returns:
            Trade details
        """
        if symbol not in self.stock_holdings:
            return {'error': f'No stock holdings for {symbol}'}

        shares_owned = self.stock_holdings[symbol]['shares']
        max_contracts = shares_owned // 100

        if max_contracts == 0:
            return {'error': 'Insufficient shares for covered calls'}

        # Use all available shares for covered calls
        contracts = max_contracts
        premium_received = premium * contracts * 100

        # Create position
        position = {
            'id': len(self.positions),
            'symbol': symbol,
            'type': 'covered_call',
            'entry_date': datetime.now(),
            'expiry': expiry,
            'strike': strike,
            'contracts': contracts,
            'premium_received': premium_received,
            'delta': delta,
            'entry_stock_price': current_price,
            'shares_covered': contracts * 100,
            'status': 'open'
        }

        self.positions.append(position)
        self.current_capital += premium_received

        # Record trade
        self.trade_history.append({
            'date': datetime.now(),
            'action': 'sell_cc',
            'symbol': symbol,
            'contracts': contracts,
            'strike': strike,
            'premium_received': premium_received,
            'position_id': position['id']
        })

        return position

    def handle_call_assignment(self, position_id: int, assignment_price: float) -> Dict:
        """
        Handle assignment of covered calls.

        Args:
            position_id: Position identifier
            assignment_price: Price at which calls were assigned

        Returns:
            Assignment details
        """
        position = next((p for p in self.positions if p['id'] == position_id), None)
        if not position or position['type'] != 'covered_call':
            return {'error': 'Invalid position for assignment'}

        symbol = position['symbol']
        contracts = position['contracts']
        shares_sold = contracts * 100
        total_proceeds = assignment_price * shares_sold

        # Calculate gain/loss on stock
        holding = self.stock_holdings[symbol]
        stock_cost_basis = (shares_sold / holding['shares']) * holding['total_cost']
        stock_pnl = total_proceeds - stock_cost_basis

        # Update stock holdings
        holding['shares'] -= shares_sold
        holding['total_cost'] -= stock_cost_basis

        if holding['shares'] > 0:
            holding['avg_cost'] = holding['total_cost'] / holding['shares']
        else:
            # No more shares, remove from holdings
            del self.stock_holdings[symbol]

        # Close call position
        position['status'] = 'assigned'
        position['assignment_price'] = assignment_price
        position['assignment_date'] = datetime.now()
        position['stock_pnl'] = stock_pnl

        # Add proceeds to capital
        self.current_capital += total_proceeds

        # Record assignment
        assignment_details = {
            'date': datetime.now(),
            'action': 'call_assignment',
            'symbol': symbol,
            'shares_sold': shares_sold,
            'assignment_price': assignment_price,
            'total_proceeds': total_proceeds,
            'stock_pnl': stock_pnl,
            'position_id': position_id
        }

        self.trade_history.append(assignment_details)
        return assignment_details

    def close_option_position(self, position_id: int, closing_premium: float) -> Dict:
        """
        Buy back option to close position before expiration.

        Args:
            position_id: Position identifier
            closing_premium: Premium paid to close position

        Returns:
            Closing details
        """
        position = next((p for p in self.positions if p['id'] == position_id), None)
        if not position or position['status'] != 'open':
            return {'error': 'Invalid position to close'}

        contracts = position['contracts']
        cost_to_close = closing_premium * contracts * 100
        premium_pnl = position['premium_received'] - cost_to_close

        # Update capital
        self.current_capital -= cost_to_close

        # Release cash collateral for CSPs
        if position['type'] == 'cash_secured_put':
            self.current_capital += position['cash_secured']

        # Close position
        position['status'] = 'closed'
        position['closing_premium'] = closing_premium
        position['close_date'] = datetime.now()
        position['premium_pnl'] = premium_pnl

        # Record trade
        close_details = {
            'date': datetime.now(),
            'action': 'close_option',
            'symbol': position['symbol'],
            'type': position['type'],
            'premium_pnl': premium_pnl,
            'position_id': position_id
        }

        self.trade_history.append(close_details)
        return close_details

    def get_wheel_performance(self) -> Dict:
        """Get options wheel strategy performance summary."""
        total_premium_collected = sum(
            trade['premium_received'] for trade in self.trade_history
            if trade['action'] in ['sell_csp', 'sell_cc']
        )

        total_premium_paid = sum(
            pos.get('premium_pnl', 0) for pos in self.positions
            if pos['status'] == 'closed' and pos.get('premium_pnl', 0) < 0
        )

        closed_positions = [p for p in self.positions if p['status'] in ['closed', 'assigned']]
        total_option_pnl = sum(pos.get('premium_pnl', pos.get('premium_received', 0)) for pos in closed_positions)

        stock_pnl = sum(
            trade.get('stock_pnl', 0) for trade in self.trade_history
            if trade['action'] == 'call_assignment'
        )

        total_return = (self.current_capital - self.initial_capital) / self.initial_capital

        # Calculate current stock value
        current_stock_value = sum(
            holding['shares'] * holding['avg_cost']  # Using cost basis as proxy
            for holding in self.stock_holdings.values()
        )

        return {
            'total_premium_collected': total_premium_collected,
            'total_option_pnl': total_option_pnl,
            'stock_pnl': stock_pnl,
            'total_pnl': total_option_pnl + stock_pnl,
            'total_return_pct': total_return * 100,
            'current_capital': self.current_capital,
            'current_stock_value': current_stock_value,
            'total_portfolio_value': self.current_capital + current_stock_value,
            'open_positions': len([p for p in self.positions if p['status'] == 'open']),
            'closed_positions': len(closed_positions),
            'current_holdings': dict(self.stock_holdings)
        }