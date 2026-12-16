import {
  createInitialPhysicsCarState,
  stepPhysics,
  NEATRACING_PHYSICS_SLIP_CHATTER_BAND_RAD,
  NEATRACING_PHYSICS_SURFACE_ROAD,
} from '../examples/neatRacing/physics/physics.step.service';
import { computeSlipAngle } from '../examples/neatRacing/physics/drift.model';

const ROAD_SURFACE_RESOLVER = () => NEATRACING_PHYSICS_SURFACE_ROAD;

const steerInput = { throttle: 1, brake: 0, steer: -1 };

test('scratch: slip movement distribution in drift lane', () => {
  let state = createInitialPhysicsCarState(42);
  state = {
    ...state,
    x: 0,
    y: 0,
    heading: 0,
    speed: 89 * 0.44704,
    slipAngle: -0.3,
    lateralVelocity: Math.tan(-0.3) * state.speed,
  };

  const moves: number[] = [];
  let prevSlip = state.slipAngle;
  const TICKS = 300;
  for (let i = 0; i < TICKS; i += 1) {
    state = stepPhysics(state, steerInput, ROAD_SURFACE_RESOLVER);
    const rederived = computeSlipAngle(state.lateralVelocity, state.speed);
    moves.push(Math.abs(rederived - prevSlip));
    prevSlip = state.slipAngle;
  }

  const sorted = [...moves].sort((a, b) => a - b);
  const min = sorted[0];
  const max = sorted[sorted.length - 1];
  const median = sorted[Math.floor(sorted.length / 2)];
  const countUnder = (limit: number) =>
    moves.filter((m) => m <= limit).length;
  // eslint-disable-next-line no-console
  console.log(`band constant = ${NEATRACING_PHYSICS_SLIP_CHATTER_BAND_RAD}`);
  // eslint-disable-next-line no-console
  console.log(`min move = ${min}`);
  // eslint-disable-next-line no-console
  console.log(`median move = ${median}`);
  // eslint-disable-next-line no-console
  console.log(`max move = ${max}`);
  // eslint-disable-next-line no-console
  console.log(`count <= 0.001 = ${countUnder(0.001)}`);
  // eslint-disable-next-line no-console
  console.log(`count <= 0.0005 = ${countUnder(0.0005)}`);
  // eslint-disable-next-line no-console
  console.log(`count <= 0.0001 = ${countUnder(0.0001)}`);
  // eslint-disable-next-line no-console
  console.log(`count <= 0.00005 = ${countUnder(0.00005)}`);
  // eslint-disable-next-line no-console
  console.log(`count <= 0.00001 = ${countUnder(0.00001)}`);
  // eslint-disable-next-line no-console
  console.log(`count <= 0.000005 = ${countUnder(0.000005)}`);
  // eslint-disable-next-line no-console
  console.log(`count <= 0.000001 = ${countUnder(0.000001)}`);
  expect(true).toBe(true);
});
